/** Map icons point along local +x. The replay camera supplies position and heading. */
export function VehicleMarker({ carId, color }: { carId?: string; color: string }) {
  const formula = carId === "red-bull-rb19-2023";
  const roadster = carId === "mazda-mx5-2024-sport";
  const porsche = carId === "porsche-911-gt3-rs-992";
  const coupe = porsche || carId === "toyota-gr86-6mt";
  const trim = "#fff4e4";
  const dark = "#12161b";
  return (
    <g fill={color} stroke={trim} strokeWidth=".8" strokeLinejoin="round" aria-hidden="true">
      {formula ? <>
        <path fill={dark} d="M-8 -5H-6V5H-8Z M5 -5H6V5H5Z" />
        <path fill={dark} d="M-9.5 -6h5v3.5h-5z M-9.5 2.5h5v3.5h-5z M4 -6h4v3h-4z M4 3h4v3h-4z" />
        <path d="M-12 -4.7h2.5v9.4H-12Z M10 -5.2h2.5V5.2H10L9 2V-2Z" />
        <path d="M-10 -1.3L-6 -1.6L-3 -3.4H1L3 -1.6L11 -.8V.8L3 1.6L1 3.4H-3L-6 1.6L-10 1.3Z" />
        <ellipse cx=".5" rx="2" ry="1.3" fill={dark} />
      </> : coupe ? <>
        <path fill={dark} d={porsche ? "M-10 -5H-5V5H-10ZM5 -5H10V5H5Z" : "M-9 -5H-5V5H-9ZM5 -5H9V5H5Z"} />
        <path d={porsche
          ? "M-11 -4Q-9 -6 -5 -5L-3 -7Q0 -8 3 -6L5 -5Q10 -6 11 -3V3Q10 6 5 5L3 7Q0 8 -3 6L-5 5Q-9 6 -11 4Q-13 0 -11 -4Z"
          : "M-10 -4Q-8 -6 -4 -5L-2 -7Q2 -7 4 -5L8 -4Q11 -3 11 0Q11 4 8 5L4 5L2 7Q-2 7 -4 5L-8 5Q-11 4 -11 0Q-11 -3 -10 -4Z"} />
        <path fill={dark} stroke="none" d="M-4 -4L2 -4Q5 0 2 4L-4 4Q-6 0 -4 -4Z" />
        <path fill="#577282" stroke="none" d={porsche ? "M2 -4L5 -4L4 0L2 0ZM2 1L4 1L5 4L2 4Z" : "M2 -4L5 -3L4 0L2 0ZM2 1L4 1L5 4L2 4Z"} />
        {porsche && <path fill={trim} stroke="none" d="M-11-6H-5V-5H-11ZM5-5H11V-6H5Z"/>}
        <path stroke={color} strokeWidth="1.3" d={porsche ? "M-6 -5L-3 -3 M-6 5L-3 3 M5 -5L7 -3 M5 5L7 3" : "M-5 -5L-3 -3 M-5 5L-3 3"} />
      </> : <>
        <path d="M-10 -4Q-8 -5.6 -3 -5L3 -4.8Q10 -5.8 11 -3L11 3Q10 5.8 3 4.8L-3 5Q-8 5.6 -10 4Q-12 0 -10 -4Z" />
        <path fill={dark} stroke="none" d="M-6 -3.6L2 -4Q5 0 2 4L-6 3.6Q-8 0 -6 -3.6Z" />
        <path fill="#577282" stroke="none" d="M0 -3.6L2 -4Q5 0 2 4L0 3.6Q2 0 0 -3.6Z" />
        {roadster
          ? <path stroke={color} strokeWidth="1.4" d="M-4 -3V-1 M-4 1V3" />
          : <rect stroke="none" x="-5" y="-3.5" width="5" height="7" rx="1" />}
        <path strokeWidth="1.5" d="M9 -4L10 -2 M9 4L10 2" />
      </>}
    </g>
  );
}
