#!/usr/bin/env python3
import cv2
import argparse
import textwrap

def main():
    parser = argparse.ArgumentParser(
        description="Pick ROI on RTSP stream and print x y w h",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Usage:
              roi_picker.py --rtsp rtsp://user:pass@ip/stream
            Press ENTER after selecting ROI to accept, or c to cancel and reselect.
            Quit with q.
        """))
    parser.add_argument("--rtsp", required=True, help="RTSP url")
    parser.add_argument("--timeout", type=int, default=10, help="seconds to wait on open")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.rtsp)
    if not cap.isOpened():
        print("Failed to open RTSP.")
        return
    cv2.namedWindow("roi", cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Read failed, exiting.")
            break
        cv2.imshow("roi", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') or key == ord('\r') or key == 13:
            roi = cv2.selectROI("roi", frame, fromCenter=False, showCrosshair=True)
            if roi == (0, 0, 0, 0):
                print("Empty ROI, press q to quit or select again.")
                continue
            x, y, w, h = map(int, roi)
            print(f"{x} {y} {w} {h}")
            break
        if key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
