import React, { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import * as posedetection from "@tensorflow-models/pose-detection";
import "@tensorflow/tfjs-backend-webgl";

type Rep = {
  index: number;
  start: number;   // ms (performance.now)
  end: number;     // ms
  totalMs: number;
  romDeg: number;
};

function elbowAngleDeg(
  shoulder: posedetection.Keypoint,
  elbow: posedetection.Keypoint,
  wrist: posedetection.Keypoint
) {
  const ax = shoulder.x - elbow.x, ay = shoulder.y - elbow.y;
  const bx = wrist.x - elbow.x, by = wrist.y - elbow.y;
  const dot = ax * bx + ay * by;
  const na = Math.hypot(ax, ay);
  const nb = Math.hypot(bx, by);
  if (na === 0 || nb === 0) return null;
  let cos = dot / (na * nb);
  cos = Math.min(1, Math.max(-1, cos));
  return (Math.acos(cos) * 180) / Math.PI;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [count, setCount] = useState(0);
  const [reps, setReps] = useState<Rep[]>([]);
  const [currentAngle, setCurrentAngle] = useState<number | null>(null);

  const [setActive, setSetActive] = useState(false);
  const [setStartedAt, setSetStartedAt] = useState<number | null>(null);
  const [setEndedAt, setSetEndedAt] = useState<number | null>(null);

  const [userId, setUserId] = useState("demo-user");
  const [exercise, setExercise] = useState("Bicep Curl");
  const [weight, setWeight] = useState<number | "">("");
  const [side, setSide] = useState<"left" | "right" | "none">("right");

  const stateRef = useRef<"IDLE" | "LOWERING" | "RAISING">("IDLE");
  const repStartRef = useRef<number | null>(null);
  const minAngleRef = useRef<number>(999);
  const maxAngleRef = useRef<number>(-999);

  const EXTENDED = 160;
  const CONTRACTED = 55;
  const DEADBAND = 8;
  const CONF_MIN = 0.3;

  useEffect(() => {
    let detector: posedetection.PoseDetector;
    let raf = 0;
    let angleMA: number[] = [];

    async function init() {
      await tf.setBackend("webgl");

      const v = videoRef.current!;
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: 640, height: 480 },
      });
      v.srcObject = stream;
      await v.play();

      detector = await posedetection.createDetector(
        posedetection.SupportedModels.MoveNet,
        { modelType: posedetection.movenet.modelType.SINGLEPOSE_LIGHTNING }
      );

      const loop = async () => {
        const poses = await detector.estimatePoses(v, { flipHorizontal: true });
        draw(v, poses);
        if (setActive) process(poses);
        raf = requestAnimationFrame(loop);
      };
      loop();
    }

    function draw(video: HTMLVideoElement, poses: posedetection.Pose[]) {
      const c = canvasRef.current!;
      c.width = video.videoWidth;
      c.height = video.videoHeight;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(video, 0, 0, c.width, c.height);
      ctx.fillText(setActive ? "SET: ACTIVE" : "SET: INACTIVE", 10, 20);
    }

    function smoothAngle(a: number | null) {
      if (a == null) return null;
      angleMA.push(a);
      if (angleMA.length > 5) angleMA.shift();
      const mean = angleMA.reduce((s, x) => s + x, 0) / angleMA.length;
      return mean;
    }

    function process(poses: posedetection.Pose[]) {
      const pose = poses[0];
      if (!pose) return;
      const get = (name: posedetection.Keypoint["name"]) =>
        pose.keypoints.find(k => k.name === name);

      const shoulder = get(side === "right" ? "right_shoulder" : "left_shoulder");
      const elbow = get(side === "right" ? "right_elbow" : "left_elbow");
      const wrist = get(side === "right" ? "right_wrist" : "left_wrist");
      if (!shoulder || !elbow || !wrist) return;
      if ((shoulder.score ?? 0) < CONF_MIN || (elbow.score ?? 0) < CONF_MIN || (wrist.score ?? 0) < CONF_MIN) return;

      let ang = elbowAngleDeg(shoulder, elbow, wrist);
      ang = smoothAngle(ang);
      if (ang == null) return;

      setCurrentAngle(ang);
      const t = performance.now();
      minAngleRef.current = Math.min(minAngleRef.current, ang);
      maxAngleRef.current = Math.max(maxAngleRef.current, ang);

      switch (stateRef.current) {
        case "IDLE":
          if (ang > EXTENDED - DEADBAND) {
            stateRef.current = "LOWERING";
            repStartRef.current = t;
            minAngleRef.current = 999;
            maxAngleRef.current = -999;
          }
          break;
        case "LOWERING":
          if (ang < CONTRACTED + DEADBAND) {
            stateRef.current = "RAISING";
          }
          break;
        case "RAISING":
          if (ang > EXTENDED - DEADBAND) {
            if (repStartRef.current != null) {
              const repEnd = t;
              const repTotal = repEnd - repStartRef.current;
              const rom = Math.max(0, maxAngleRef.current - minAngleRef.current);
              setCount(c => c + 1);
              setReps(prev => [
                ...prev,
                { index: prev.length + 1, start: repStartRef.current!, end: repEnd, totalMs: repTotal, romDeg: rom },
              ]);
            }
            stateRef.current = "LOWERING";
            repStartRef.current = t;
            minAngleRef.current = 999;
            maxAngleRef.current = -999;
          }
          break;
      }
    }

    init();
    return () => cancelAnimationFrame(raf);
  }, [setActive, side]);

  return (
    <div>
      <h1>Rep Counter</h1>
      <video ref={videoRef} style={{ display: "none" }} />
      <canvas ref={canvasRef} style={{ maxWidth: 640 }} />
    </div>
  );
}
