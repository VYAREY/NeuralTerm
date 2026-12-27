"""Synthetic sample gallery and training dashboard. No ML framework is needed."""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from . import (ProgressBar, BatchMatrix, Spinner, Chart, ActivationMap, Frame, Live,
               PALETTES, stack, beside, PROGRESS_STYLES, BATCH_STYLES, SPINNER_STYLES,
               CHART_STYLES, FIELD_STYLES)
from .core import WHITE

MUTED = (147, 153, 165)


GROUPS = {'bars':PROGRESS_STYLES,'batches':BATCH_STYLES,'spinners':SPINNER_STYLES,
          'charts':CHART_STYLES,'fields':FIELD_STYLES}


def sample_loss(n: int=64) -> list[float]:
    return [.17 + 1.15*math.exp(-i/19) + .035*math.sin(i*1.6) for i in range(n)]


def sample_field() -> list[list[float]]:
    return [[math.sin(x*.31+y*.22)*math.cos(y*.51-x*.12) for x in range(40)] for y in range(20)]


def _widget(category: str, style: str, theme: str, width: int, p: float, t: float) -> Frame:
    if category == 'bars':
        return ProgressBar(style=style,width=width,height=2,theme=theme).render(p*100,time=t)
    if category == 'batches':
        columns=max(1,min(12,width//2));done=round(96*p)
        return BatchMatrix(96,columns=columns,style=style,theme=theme).render(done,values=sample_loss(96))
    if category == 'spinners':
        return Spinner(style,width=min(8,width),theme=theme).render(t)
    if category == 'charts':
        values=sample_loss()
        if style=='dual_trace':
            return Chart(style=style,width=width,height=4,theme=theme).render(values,series=[[v+.14+.025*math.cos(i) for i,v in enumerate(values)]])
        if style=='stacked_bands':
            return Chart(style=style,width=width,height=4,theme=theme).render(values,series=[[.2+.15*math.sin(i*.27) for i in range(len(values))]])
        if style=='stair_plot': values=[.003,.003,.001,.001,.0003,.0003,.0001,.0001]
        return Chart(style=style,width=width,height=4,theme=theme).render(values,time=t)
    return ActivationMap(style=style,width=width,height=4,theme=theme).render(sample_field())


def gallery(category: str, theme: str, progress: float, t: float, *, selected: str | None=None, width: int=80) -> Frame:
    styles=(selected,) if selected else GROUPS[category]
    header=Frame.text(f'neural/term  |  {category.upper()}  |  simulated data',WHITE)
    cards=[]
    colors=tuple(PALETTES)
    for i,style in enumerate(styles):
        color=colors[i%len(colors)] if theme=='curated' else theme
        body=_widget(category,style,color,max(8,min(42,width-9 if category=='bars' else width-1)),progress,t)
        cards.append(stack(Frame.text(style,MUTED),body))
    if category=='spinners' and width>=44:
        lines=[beside(*cards[i:i+3],gap=4) for i in range(0,len(cards),3)]
    elif category in ('batches','fields','charts') and width>=75:
        cards=[]
        for i,style in enumerate(styles):
            color=colors[i%len(colors)] if theme=='curated' else theme
            cards.append(stack(Frame.text(style,MUTED),_widget(category,style,color,(width-4)//2,progress,t)))
        lines=[beside(*cards[i:i+2],gap=4) for i in range(0,len(cards),2)]
    else: lines=cards
    return stack(header,*lines,gap=1)


def training_dashboard(theme: str, progress: float, t: float, width: int=80) -> Frame:
    theme='ice' if theme=='curated' else theme
    w=max(8,min(60,width-8));epochs=20
    done_epochs=min(epochs,progress*epochs);epoch=min(epochs,int(done_epochs)+1)
    batches=96 if progress==1 else int((done_epochs%1)*96)
    losses=sample_loss(max(1,round(progress*64)))
    avg=losses[-1]
    return stack(
        Frame.text('NEURAL/TERM  /  TRAINING DEMO',WHITE),
        Frame.text('resnet18 / cifar10 (synthetic telemetry)',MUTED),
        Frame.text(f'Epoch {epoch:02d}/{epochs}'),
        ProgressBar(epochs,width=w,style='dither_edge',theme=theme).render(done_epochs,time=t),
        Frame.text(f'Batches in epoch: {batches}/96'),
        BatchMatrix(96,columns=max(1,min(16,width//2)),style='serpentine',theme='orchid').render(batches),
        Frame.text(f'Train loss: {avg:.4f}  |  {len(losses)} samples'),
        Chart(style='dither_area',width=w,height=5,theme='mint').render(losses),
        beside(Spinner('helix',theme=theme).render(t),Frame.text('forward / backward'),gap=2),
        gap=0)


def main(argv: list[str] | None = None):
    parser=argparse.ArgumentParser(description='NeuralTerm design gallery (synthetic data)')
    parser.add_argument('category',nargs='?',default='dashboard',choices=['dashboard',*GROUPS])
    parser.add_argument('--style',help='show one named style in the selected category')
    parser.add_argument('--theme',default='curated',choices=['curated',*PALETTES])
    parser.add_argument('--progress',type=float,default=64.,help='completion percentage (0..100)')
    parser.add_argument('--animate',action='store_true',help='animate for --seconds')
    parser.add_argument('--seconds',type=float,default=10)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--no-color',action='store_true')
    parser.add_argument('--ansi256',action='store_true',help='use 256-color instead of RGB')
    parser.add_argument('--list',action='store_true',help='list styles')
    parser.add_argument('--renderer',choices=['terminal','graphics','unicode','pixel','window'],default='terminal')
    parser.add_argument('--protocol',choices=['auto','sixel','kitty'],default='auto',help='inline graphics protocol')
    parser.add_argument('--check',action='store_true',help='print a small inline color test')
    parser.add_argument('--page',type=int,default=1,help='page of the pixel gallery')
    parser.add_argument('--preview',metavar='FILE.png',help='export the native pixel gallery as PNG; no terminal graphics needed')
    args=parser.parse_args(argv)
    if not 0<=args.progress<=100 or not math.isfinite(args.seconds) or not math.isfinite(args.speed) or args.seconds<=0 or args.speed<=0:
        parser.error('progress must be 0..100 and seconds/speed must be finite and positive')
    args.renderer = {"terminal": "unicode", "graphics": "window"}.get(args.renderer, args.renderer)
    if args.style and (args.category=='dashboard' or args.style not in GROUPS[args.category]): parser.error('unknown style for category')
    if args.list:
        for group,styles in GROUPS.items(): print(group+': '+', '.join(styles))
        return
    if args.check and (args.preview or args.renderer=='window'):
        parser.error('--check is for inline graphics only')
    if args.check:
        args.renderer='pixel'
    if args.renderer=='pixel' and not args.preview:
        from .transport import detect_protocol
        if args.protocol=='auto':
            args.protocol=detect_protocol()
        if not sys.stdout.isatty() or not args.protocol:
            if args.check:
                print('No recognized graphics terminal. Try --check --protocol sixel in a terminal or use --renderer window.')
                return
            print('Inline graphics unavailable or unknown. Using Unicode. For pixels use --renderer window.',file=sys.stderr)
            args.renderer='unicode'
    if args.renderer in ('pixel','window') or args.preview:
        try:
            from .pixel import run_pixel
        except ImportError as exc:
            parser.error(f'pixel renderer requires Pillow: pip install Pillow ({exc})')
        if args.no_color:args.theme='monochrome'
        run_pixel(args,GROUPS,parser);return
    terminal=shutil.get_terminal_size((80,24));width=max(16,terminal.columns-1)
    def render(p: float,t: float):
        return training_dashboard(args.theme,p,t,width=width) if args.category=='dashboard' else gallery(args.category,args.theme,p,t,selected=args.style,width=width)
    depth=256 if args.ansi256 else 24
    if not args.animate or not sys.stdout.isatty():
        print(render(args.progress/100,0).ansi(not args.no_color and sys.stdout.isatty(),depth))
        return
    frame=render(args.progress/100,0)
    if frame.height >= terminal.lines-1:
        parser.error('gallery is taller than the terminal; use --style or enlarge your terminal for animation')
    try:
        with Live(fps=12,color=not args.no_color,depth=depth) as live:
            start=time.monotonic()
            while True:
                t=time.monotonic()-start
                p=(args.progress/100+t*.07*args.speed)%1
                live.update(render(p,t*args.speed),force=True)
                if t>=args.seconds: break
                time.sleep(1/12)
    except KeyboardInterrupt:
        pass
