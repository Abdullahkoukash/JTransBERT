import os
import argparse
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob

def find_best_epoch(log_dir):
    """
    Returns: (best_epoch_int, min_loss_float) or (None, None)
    """
    event_files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    if not event_files:
        print(f"No event files found in {log_dir}")
        return None, None

    latest_event = max(event_files, key=os.path.getmtime)
    print(f"[Auto-Select] Reading events from: {latest_event}")

    ea = EventAccumulator(latest_event)
    ea.Reload()

    # 'Val_Epoch/Total_Loss'
    tags = ea.Tags()['scalars']
    
    target_metric = "Val_Epoch/Total_Loss"
    if target_metric not in tags:
        candidates = [t for t in tags if "Val" in t and "Loss" in t and "Total" in t]
        if candidates:
            target_metric = candidates[0]
        else:
            print(f"Metric '{target_metric}' not found. Available: {tags}")
            return None, None

    events = ea.Scalars(target_metric)
    
    best_epoch = -1
    min_loss = float('inf')

    for event in events:
        epoch = event.step
        loss = event.value
        
        if loss < min_loss:
            min_loss = loss
            best_epoch = epoch

    return best_epoch, min_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, required=True, help="Path to 'runs' directory")
    args = parser.parse_args()
    
    ep, loss = find_best_epoch(args.log_dir)
    if ep is not None:
        print(f"Best: ep{ep+1} | Loss: {loss:.6f}")

    if ep is not None:
        print(f"Best: ep{ep+1} | Loss: {loss:.6f}")
