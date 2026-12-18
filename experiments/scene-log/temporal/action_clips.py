"""Local RGB training clips for MMAction2 VideoDataset. No network calls."""
import argparse
import json
import math
from pathlib import Path

import cv2

LABELS = ['background', 'return', 'approach', 'separation', 'handshake', 'handoff']


def export(video, report, output):
    if not video.is_file():
        raise ValueError('Supply a local video')
    reviews = json.loads(report.read_text())['reviews']
    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0 < fps < 1000 or n < 16:
            raise ValueError('Expected a readable video of at least 16 frames')
        output.mkdir(parents=True, exist_ok=False)
        lines = []
        for i, review in enumerate(reviews):
            kind = review.get('kind')
            if review.get('confirmed') is not True or kind not in LABELS:
                continue
            t = float(review['t'])
            if not math.isfinite(t) or not 0 <= t < n/fps:
                raise ValueError('Review outside video')
            # 32 frames across roughly three seconds at 10 Hz. Keep real
            # frame spacing for slow inputs, including short clips.
            count = min(32,n)
            span = min(n-1,max(count-1,round(3*fps)))
            start = max(0,min(n-1-span,round(t*fps)-span//2))
            indexes = {round(j*span/(count-1)) for j in range(count)}
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
                raise ValueError('Seek failed')
            name = f'event_{i:05d}.mp4'
            writer = cv2.VideoWriter(str(output/name),cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps*(count-1)/span,(224,224))
            try:
                if not writer.isOpened():
                    raise ValueError('MPEG-4 encoder unavailable')
                for j in range(span+1):
                    ok,frame = cap.read()
                    if not ok:
                        raise ValueError('Short decode')
                    if j not in indexes:
                        continue
                    h,w = frame.shape[:2]
                    if all(k in review for k in ('x','y')):
                        x,y = float(review['x']),float(review['y'])
                        if not (0<=x<=1 and 0<=y<=1):
                            raise ValueError('Invalid crop')
                        side = min(w,h,max(1,round(h*.65)))
                        left = max(0,min(w-side,round(x*w)-side//2))
                        top = max(0,min(h-side,round(y*h)-side//2))
                        frame = frame[top:top+side,left:left+side]
                    else:
                        frame = cv2.copyMakeBorder(frame,0,max(0,w-h),0,max(0,h-w),cv2.BORDER_CONSTANT)
                    writer.write(cv2.resize(frame,(224,224)))
            finally:
                writer.release()
            lines.append(f'{name} {LABELS.index(kind)}\n')
        (output/'labels.txt').write_text('\n'.join(LABELS)+'\n')
        (output/'annotations.txt').write_text(''.join(lines))
        return len(lines)
    finally:
        cap.release()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('video','report','output'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    print(export(args.video,args.report,args.output),'confirmed clips')
