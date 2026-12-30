"""Recognize objects in a picture or a live USB camera feed."""

import argparse
import json
from collections import Counter
import base64
from pathlib import Path


from camera_vision import CameraVision


def write_json(parser, path, data):
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + chr(10)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(text)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'Could not write JSON: {exc}\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--image-dir', type=Path, help='Analyze images directly inside a directory')
    source.add_argument('--camera', type=int, help='USB camera index')
    parser.add_argument('--targets', default='', help='Comma-separated objects to look for')
    parser.add_argument('--describe', action='store_true', help='Summarize the detected objects')
    parser.add_argument('--output', type=Path, help='Save an annotated JPEG in image mode')
    parser.add_argument('--json-output', type=Path,
                        help='Save detections and object counts to a new JSON file (image or directory mode)')
    args = parser.parse_args()
    if args.output is not None and args.image is None:
        parser.error('--output requires --image')
    if args.json_output is not None:
        if args.camera is not None:
            parser.error('--json-output requires --image or --image-dir')
        if args.json_output.exists() or args.json_output.is_symlink():
            parser.error('--json-output already exists')
    if args.image_dir is not None and args.json_output is None:
        parser.error('--image-dir requires --json-output')
    if args.output is not None and args.json_output is not None:
        if args.output.resolve() == args.json_output.resolve():
            parser.error('--output and --json-output must be different files')

    vision = CameraVision()
    if args.image_dir is not None:
        supported = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        try:
            if not args.image_dir.is_dir():
                raise ValueError('Image directory does not exist or is not a directory.')
            files = sorted((p for p in args.image_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in supported),
                           key=lambda p: p.name)
        except (OSError, ValueError) as exc:
            parser.exit(2, f'{exc}\n')
        if not files:
            parser.exit(2, 'No supported images found in directory.\n')
        labels = tuple(dict.fromkeys(word.strip() for word in args.targets.split(',') if word.strip()))
        if len(args.targets) > 200 or len(labels) > 8:
            parser.error('Enter up to eight objects and 200 characters total.')
        images = []
        totals = Counter()
        failed = 0
        for path in files:
            try:
                result = vision.analyze(path.read_bytes(), args.targets, args.describe)
                if result is None:
                    raise ValueError('Recognizer is busy.')
                counts = Counter(item['label'] for item in result['boxes'])
                totals.update(counts)
                images.append({'file': path.name, 'status': 'ok',
                               'boxes': result['boxes'], 'counts': dict(counts),
                               'description': result['description']})
            except (OSError, ValueError) as exc:
                failed += 1
                images.append({'file': path.name, 'status': 'error', 'error': str(exc)})
        report = {'schema_version': 1, 'targets': list(labels),
                  'processed': len(files) - failed, 'failed': failed,
                  'object_detections': dict(sorted(totals.items())),
                  'images': images,
                  'note': 'Counts are detections summed across images; the same object in multiple images is counted again.'}
        write_json(parser, args.json_output, report)
        print(f"Processed {len(files) - failed} image(s); {failed} failed. Saved {args.json_output}")
        if failed:
            parser.exit(1)
        return

    if args.image is not None:
        jpeg = args.image.read_bytes()
        result = vision.analyze(jpeg, args.targets, args.describe)
        for item in result['boxes']:
            print(f"{item['label']}: {item['confidence']:.0%}")
        if args.describe:
            print(result['description'])
        if not result['boxes'] and not args.describe:
            print('No matching objects detected.')
        if args.json_output is not None:
            if result is None:
                parser.exit(1, 'Recognizer is busy.\n')
            counts = Counter(item['label'] for item in result['boxes'])
            write_json(parser, args.json_output, {
                'schema_version': 1,
                'targets': list(dict.fromkeys(w.strip() for w in args.targets.split(',') if w.strip())),
                'processed': 1, 'failed': 0,
                'object_detections': dict(sorted(counts.items())),
                'images': [{'file': args.image.name, 'status': 'ok',
                            'boxes': result['boxes'], 'counts': dict(counts),
                            'description': result['description']}]})
        if args.output is not None:
            args.output.write_bytes(base64.b64decode(result['annotated']) if result['annotated']
                                    else jpeg)
        return

    import cv2
    camera = cv2.VideoCapture(args.camera)
    previous_description = ''
    try:
        if not camera.isOpened():
            parser.exit(1, f'Cannot open camera {args.camera}\n')
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        camera.set(cv2.CAP_PROP_FPS, 10)
        while True:
            ok, frame = camera.read()
            if not ok:
                parser.exit(1, 'Camera stopped sending frames.\n')
            ok, jpeg = cv2.imencode('.jpg', frame)
            if not ok:
                parser.exit(1, 'Could not encode camera frame.\n')
            result = vision.analyze(jpeg.tobytes(), args.targets, args.describe)
            if args.describe and result['description'] != previous_description:
                previous_description = result['description']
                print(previous_description, flush=True)
            if result['annotated']:
                import numpy as np
                data = np.frombuffer(base64.b64decode(result['annotated']), np.uint8)
                frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            cv2.imshow('RoboRecognizer (Q to quit)', frame)
            if cv2.waitKey(1) & 0xff == ord('q'):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
