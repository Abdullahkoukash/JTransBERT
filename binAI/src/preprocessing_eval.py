import torch
import re

def process_file_content(content, tokenizer, normalizer, min_func_len=20, max_len=512):
    """
    Parses file content (with ### FUNC markers), resolves jumps, and returns a list of data dicts.
    Returns: [ {"input_ids": tensor, "attention_mask": tensor, "labels_jtp": tensor, "func_name": str}, ... ]
    
    DUPLICATED LOGIC FROM preprocess.py (to avoid modifying the original stable script).
    """
    
    # --- PERFORMANCE OPTIMIZATION ---
    vocab_dict = tokenizer.get_vocab()
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    
    # Cache fallback ID for [CONST]
    const_token_str = normalizer.TOK_CONST
    const_id = vocab_dict.get(const_token_str, tokenizer.unk_token_id)

    lines = content.splitlines()
    current_func_lines = []
    current_func_name = "unknown"
    in_func = False
    file_functions = [] # List of (name, lines)

    for line in lines:
        if line.startswith("### FUNC:"):
            in_func = True
            current_func_lines = []
            try:
                current_func_name = line.split(":", 1)[1].strip()
            except:
                current_func_name = "unknown"
        elif line.startswith("### ENDFUNC"):
            in_func = False
            if current_func_lines: 
                file_functions.append((current_func_name, current_func_lines))
        elif in_func:
            current_func_lines.append(line)

    results = []

    for func_name, func_lines in file_functions:
        # PASS 1: Parse instructions
        parsed_instrs = []
        addr_to_instr = {}
        for line in func_lines:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                try:
                    addr = int(parts[0], 16)
                    instr_obj = {
                        "addr": addr, "mnemonic": parts[1].strip(),
                        "op_str": parts[2] if len(parts) > 2 else "",
                        "token_start_idx": -1
                    }
                    parsed_instrs.append(instr_obj)
                    addr_to_instr[addr] = instr_obj
                except: pass
        if not parsed_instrs: continue

        # PASS 2: Calculate Token Positions
        current_token_idx = 1 
        for instr in parsed_instrs:
            if current_token_idx >= max_len - 1:
                instr["token_start_idx"] = -1
            else:
                instr["token_start_idx"] = current_token_idx
            
            norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
            current_token_idx += len(tokenizer(norm_mnem, add_special_tokens=False)["input_ids"])

            clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
            for tok in clean_op.split():
                if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(r"-?\d+", tok):
                    current_token_idx += 1 
                else:
                    current_token_idx += len(tokenizer(tok, add_special_tokens=False)["input_ids"])

        # PASS 3: Generate Final Tokens & [JUMP_XXX]
        final_tokens = [cls_id]
        final_labels_jtp = [-100]

        for instr in parsed_instrs:
            if len(final_tokens) >= max_len - 1: break
            
            norm_mnem = normalizer.normalize_keep_numbers(instr["mnemonic"])
            mnem_ids = tokenizer(norm_mnem, add_special_tokens=False)["input_ids"]
            final_tokens.extend(mnem_ids)
            final_labels_jtp.extend([-100] * len(mnem_ids))

            clean_op = normalizer.normalize_keep_numbers(instr["op_str"])
            is_jump_instr = normalizer.is_jump(instr["mnemonic"])

            for tok in clean_op.split():
                ftok_id = []
                is_target = False
                tgt_idx = -1

                if re.fullmatch(r"-?0x[0-9a-fA-F]+", tok) or re.fullmatch(r"-?\d+", tok):
                    try:
                        val = int(tok, 16) if "0x" in tok.lower() else int(tok)
                        
                        # --- STRICT PAPER LOGIC START ---
                        if is_jump_instr and (val in addr_to_instr):
                            target_obj = addr_to_instr[val]
                            t_idx = target_obj["token_start_idx"]
                            
                            if t_idx != -1 and t_idx < max_len:
                                jump_token_str = f"[JUMP_{t_idx}]"
                                if jump_token_str in vocab_dict:
                                    ftok_id = [vocab_dict[jump_token_str]]
                                    is_target = True  
                                    tgt_idx = t_idx
                                else:
                                    ftok_id = [const_id]
                                    is_target = False
                            else:
                                ftok_id = [const_id]
                                is_target = False
                        else:
                            ftok_id = [const_id]
                            is_target = False
                    except:
                        ftok_id = [const_id]
                        is_target = False
                else:
                    ftok_id = tokenizer(tok, add_special_tokens=False)["input_ids"]
                
                if len(final_tokens) + len(ftok_id) >= max_len - 1: break

                final_tokens.extend(ftok_id)
                lbls = [-100] * len(ftok_id)
                if is_target: lbls[0] = tgt_idx 
                final_labels_jtp.extend(lbls)

        # FILTER: Minimum Length
        if len(final_tokens) < min_func_len:
            continue

        final_tokens.append(sep_id)
        final_labels_jtp.append(-100)
        
        # Padding
        pad_len = max_len - len(final_tokens)
        if pad_len > 0:
            final_tokens.extend([pad_id] * pad_len)
            final_labels_jtp.extend([-100] * pad_len)
        
        final_tokens = final_tokens[:max_len]
        final_labels_jtp = final_labels_jtp[:max_len]

        results.append({
            "func_name": func_name,
            "input_ids": torch.tensor(final_tokens, dtype=torch.long),
            "attention_mask": torch.tensor([1 if t != pad_id else 0 for t in final_tokens], dtype=torch.bool),
            "labels_jtp": torch.tensor(final_labels_jtp, dtype=torch.long)
        })
    return results
