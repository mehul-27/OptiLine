/** Map icons point along local +x. The replay camera supplies position and heading. */
export function VehicleMarker({ carId, color }: { carId?: string; color: string }) {
  const formula = carId === "red-bull-rb19-2023";
  const roadster = carId === "mazda-mx5-2024-sport";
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
