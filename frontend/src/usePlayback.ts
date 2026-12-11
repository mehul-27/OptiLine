import { useCallback, useEffect, useRef, useState } from "react";

export interface PlaybackControls {
  time: number;
  playing: boolean;
  playPause: () => void;
  pause: () => void;
  stop: () => void;
  seek: (time: number) => void;
  rewind: () => void;
}

export function usePlayback(duration: number, speed: number): PlaybackControls {
  const safeDuration = Number.isFinite(duration) ? Math.max(0, duration) : 0;
  const safeSpeed = Number.isFinite(speed) && speed > 0 ? speed : 1;
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const timeRef = useRef(0);

  const updateTime = useCallback((nextTime: number) => {
    timeRef.current = nextTime;
    setTime(nextTime);
  }, []);

  const seek = useCallback(
    (nextTime: number) => {
      if (!Number.isFinite(nextTime)) return;
      updateTime(Math.min(safeDuration, Math.max(0, nextTime)));
    },
    [safeDuration, updateTime],
  );

  const stop = useCallback(() => {
    setPlaying(false);
    updateTime(0);
  }, [updateTime]);

  const pause = useCallback(() => setPlaying(false), []);

  const rewind = useCallback(() => {
    updateTime(0);
  }, [updateTime]);

  const playPause = useCallback(() => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (safeDuration <= 0) return;
    if (timeRef.current >= safeDuration) updateTime(0);
    setPlaying(true);
  }, [playing, safeDuration, updateTime]);

  useEffect(() => {
    updateTime(Math.min(safeDuration, timeRef.current));
    if (safeDuration === 0) setPlaying(false);
  }, [safeDuration, updateTime]);

  useEffect(() => {
    if (!playing) return;

    let frameId = 0;
    let previousTimestamp: number | undefined;

    const advance = (timestamp: number) => {
      if (previousTimestamp !== undefined) {
        const elapsedSeconds = ((timestamp - previousTimestamp) / 1000) * safeSpeed;
        const nextTime = Math.min(safeDuration, timeRef.current + elapsedSeconds);
        updateTime(nextTime);
        if (nextTime >= safeDuration) {
          setPlaying(false);
          return;
        }
      }
      previousTimestamp = timestamp;
      frameId = window.requestAnimationFrame(advance);
    };

    frameId = window.requestAnimationFrame(advance);
    return () => window.cancelAnimationFrame(frameId);
  }, [playing, safeDuration, safeSpeed, updateTime]);

  return { time, playing, playPause, pause, stop, seek, rewind };
}
