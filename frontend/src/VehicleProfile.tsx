import type { GripConfig } from "./sandboxDynamics";

export type VehicleProfileData = {
  schemaVersion: number;
  name: string;
  peakPowerKw: number;
  sourceUrl?: string;
  referenceTopSpeedMps?: number;
  referenceTopSpeedSourceUrl?: string;
  dynamicVehicle: { massKg: number; maxSpeedMps: number };
  gripConfig: GripConfig;
};

export function powerToWeight(powerKw: number, massKg: number): string {
  return `${(1000 * powerKw / massKg).toFixed(1)}\u00a0kW/t`;
}

export function VehicleProfile({ car }: { car: VehicleProfileData }) {
  const mass = Math.round(car.dynamicVehicle.massKg);
  const frontPercent = Math.round(100 * car.gripConfig.frontStaticLoadFraction);
  return (
    <section className="vehicle-profile" aria-labelledby="vehicle-name">
      <header>
        <div><span className="vehicle-kicker">Silverstone test car</span><h2 id="vehicle-name">{car.name}</h2></div>
        {car.sourceUrl && <a href={car.sourceUrl} target="_blank" rel="noreferrer">Mazda specifications ↗</a>}
      </header>
      <dl className="vehicle-facts">
        <div><dt>Curb mass</dt><dd>{mass.toLocaleString("en-US")}&nbsp;kg</dd></div>
        <div><dt>Peak engine power</dt><dd>{Math.round(car.peakPowerKw)}&nbsp;kW</dd></div>
        <div><dt>Static weight split</dt><dd>{frontPercent}% front · {100 - frontPercent}% rear</dd></div>
        {car.referenceTopSpeedMps !== undefined && <div><dt>2.0 roadster top speed reference</dt>
          <dd>{Math.round(car.referenceTopSpeedMps * 3.6)}&nbsp;km/h{car.referenceTopSpeedSourceUrl && <> · <a href={car.referenceTopSpeedSourceUrl} target="_blank" rel="noreferrer">Mazda UK ↗</a></>}</dd>
        </div>}
      </dl>
      <details className="mass-explainer">
        <summary>How mass affects a lap</summary>
        <ul>
          <li><strong>Acceleration</strong> The same engine has less power per tonne with ballast.</li>
          <li><strong>Braking</strong> At the same speed, a heavier car carries more energy. In this model stopping also depends on tyre grip and the brake limit.</li>
          <li><strong>Cornering</strong> A heavier car needs more sideways force at the same speed. Each tyre gains force less quickly as its load rises, so extra weight reduces cornering grip per kg.</li>
          <li><strong>Aero and rolling resistance</strong> The same downforce is a smaller share of a heavier car’s weight. Rolling resistance force rises with mass.</li>
        </ul>
        <p>The model adds ballast at the centre of gravity, keeping the static front/rear percentage and yaw inertia fixed. It uses Mazda’s published specifications with estimated tyre, aero, inertia, and torque-curve inputs. The simulated driver shifts automatically.</p>
        {car.gripConfig.loadSensitivityExponent ? <p>The tyre’s force rises with load to the power of {(1 - car.gripConfig.loadSensitivityExponent).toFixed(3)}. This estimate uses a published passenger-car fit. <a href="https://doi.org/10.3390/app152212269" target="_blank" rel="noreferrer">Tyre research ↗</a></p> : null}
      </details>
    </section>
  );
}
