"""Rebuild the README animation with Pillow. Supply font paths via env on Linux."""
import math
import os
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'branch-walkthrough.gif'
BG, PAPER, INK, SOFT = '#14282e', '#faf6ea', '#14343b', '#a8bec0'
MINT, GOLD = '#78dec1', '#ffbe6f'
SANS = os.environ.get('SANS_FONT', '/System/Library/Fonts/HelveticaNeue.ttc')
MONO = os.environ.get('MONO_FONT', '/System/Library/Fonts/Menlo.ttc')

@lru_cache(None)
def font(size, mono):
    return ImageFont.truetype(MONO if mono else SANS, size)

def frame(stage, progress):
    im = Image.new('RGB', (840, 420), BG)
    d = ImageDraw.Draw(im)
    def txt(x, y, value, size, color, mono=False):
        d.text((x,y), value, font=font(size,mono), fill=color, anchor='lt')
    titles = ['Follow the taken branch', 'Replace the address', 'Hide the destination', 'Read out the function']
    txt(30, 24, 'JTRANSBERT   /   FUNCTION WALKTHROUGH', 15, MINT, True)
    txt(30, 57, titles[stage], 34, PAPER)
    for k in range(4):
        x = 660 + 36*k
        d.rounded_rectangle((x,33,x+28,37),2,fill=MINT if k==stage else '#42575b')
    d.rounded_rectangle((28,118,812,326),12,fill=PAPER)
    if stage < 3:
        rows = [('0x43a876','jge', ['0x43a881','[JUMP_i]','[LOC]'][stage]),
                ('0x43a87c','jmp','0x43a9c1'),('0x43a881','mov','rax, …')]
        txt(49,135,'pcap_set_datalink  /  x64',15,INK,True)
        for k,(addr,op,arg) in enumerate(rows):
            y=177+k*48
            if k in (0,2):
                d.rounded_rectangle((47,y-8,439,y+27),5,fill=('#ffdfae' if k==0 else '#c2eadb'))
            txt(55,y,addr,19,INK,True); txt(188,y,op,19,INK,True); txt(250,y,arg,19,INK,True)
        path=[(385,184),(414,184),(414,280),(385,280)]
        d.line(path,fill='#729c91',width=2)
        d.polygon([(381,280),(391,275),(391,285)],fill=INK)
        pos=min(153,progress*160)
        for a,b in zip(path,path[1:]):
            length=math.dist(a,b)
            if pos<=length:
                t=pos/length; x=a[0]+(b[0]-a[0])*t; y=a[1]+(b[1]-a[1])*t
                d.ellipse((x-5,y-5,x+5,y+5),fill='#af572a'); break
            pos-=length
        notes = [('TAKEN EDGE','jge skips the next','instruction and lands','on mov at 0x43a881.'),
                 ('TOKEN POSITION','The first token of mov','has position i. Its index','depends on tokenization.'),
                 ('TRAINING LABEL','The model sees [LOC].','The JTP head predicts','the original position i.')]
        note,*lines=notes[stage];txt(480,153,note,16,'#246356',True)
        for k,line in enumerate(lines):txt(480,191+k*30,line,22,INK)
    else:
        txt(49,138,'INFERENCE   /   one vector per function',16,INK,True)
        boxes=[(52,199,230,'[CLS]  tokens'),(289,199,499,'BERT encoder'),(557,199,782,'[CLS] vector')]
        for k,(x,y,r,label) in enumerate(boxes):
            d.rounded_rectangle((x,y,r,y+52),8,fill=['#ffdfae','#dce5df','#c2eadb'][k])
            d.text(((x+r)//2,y+26),label,font=font(19,True),anchor='mm',fill=INK)
            if k<2:
                d.line((r+4,225,r+51,225),fill=INK,width=2)
                px=r+5+int(min(1,max(0,progress*2-k))*41)
                d.ellipse((px-4,221,px+4,229),fill='#af572a')
        txt(53,278,'Encode each build separately, then rank candidates by cosine similarity.',20,INK)
    caps=['The fall-through instruction remains in the sequence.',
          'The jump token and position i share a learned embedding.',
          'Only selected, resolvable jumps become training questions.',
          'The retrieval score compares two functions, not two addresses.']
    txt(30,354,caps[stage],21,PAPER)
    txt(30,393,'0'+str(stage+1)+' / 04',14,SOFT,True)
    return im

if __name__ == '__main__':
    frames=[frame(i,j/14) for i in range(4) for j in range(15)]
    frames[0].save(OUT,save_all=True,append_images=frames[1:],loop=0,
                   duration=([90]*14+[1900])*4,optimize=True)
