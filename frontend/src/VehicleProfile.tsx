import type { ReactNode } from "react";
import type { GripConfig } from "./sandboxDynamics";

export type VehicleProfileData = {
  schemaVersion: number;
  carId: string;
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

export function VehicleProfile({ car, selection }: { car: VehicleProfileData; selection: ReactNode }) {
  const mass = Math.round(car.dynamicVehicle.massKg);
  const frontPercent = Math.round(100 * car.gripConfig.frontStaticLoadFraction);
  const formulaOne = car.carId === "red-bull-rb19-2023";
  return (
    <section className="vehicle-profile" aria-labelledby="vehicle-name">
      <header>
        <div><span className="vehicle-kicker">Silverstone test car</span><h2 id="vehicle-name">{car.name}</h2></div>
        {selection}
      </header>
      <dl className="vehicle-facts">
        <div><dt>{formulaOne ? "Minimum mass without fuel" : "Curb mass"}</dt><dd>{mass.toLocaleString("en-US")}&nbsp;kg</dd></div>
        <div><dt>{formulaOne ? "Estimated peak system power" : "Peak engine power"}</dt><dd>{Math.round(car.peakPowerKw)}&nbsp;kW</dd></div>
        <div><dt>{formulaOne ? "Estimated static weight split" : "Static weight split"}</dt><dd>{frontPercent}% front · {100 - frontPercent}% rear</dd></div>
        {car.referenceTopSpeedMps !== undefined && <div><dt>{formulaOne ? "Silverstone qualifying speed trap" : "2.0 roadster top speed reference"}</dt>
          <dd>{formulaOne ? (car.referenceTopSpeedMps * 3.6).toFixed(1) : Math.round(car.referenceTopSpeedMps * 3.6)}&nbsp;km/h{car.referenceTopSpeedSourceUrl && <> · <a href={car.referenceTopSpeedSourceUrl} target="_blank" rel="noreferrer">{formulaOne ? "FIA timing" : "Mazda UK"} ↗</a></>}</dd>
        </div>}
        {formulaOne && <div><dt>Silverstone qualifying pole</dt><dd>1:26.720 · <a href="https://www.fia.com/events/fia-formula-one-world-championship/season-2023/british-grand-prix/qualifying-classification" target="_blank" rel="noreferrer">FIA timing ↗</a></dd></div>}
      </dl>
      {formulaOne && <p className="vehicle-model-note">Honda RBPT 1.6-litre turbo V6 hybrid · 8 forward gears · 18-inch Pirelli slicks</p>}
      {formulaOne && <details className="mass-explainer">
        <summary>RB19 model assumptions</summary>
        <p>Gearing, slick tyre grip, weight split, and combined hybrid power are estimates. The aero setup and hybrid power curve stay fixed throughout the lap. The run starts at speed and follows a grip-aware centreline, so the driven line and lap time reflect the simulator.</p>
        {car.sourceUrl && <p><a href={car.sourceUrl} target="_blank" rel="noreferrer">Honda vehicle and power unit specifications ↗</a></p>}
      </details>}
      <details className="mass-explainer">
        <summary>How mass affects a lap</summary>
        <ul>
          <li><strong>Acceleration</strong> The same engine has less power per tonne with ballast.</li>
          <li><strong>Braking</strong> At the same speed, a heavier car carries more energy. In this model stopping also depends on tyre grip and the brake limit.</li>
          <li><strong>Cornering</strong> A heavier car needs more sideways force at the same speed. Each tyre gains force less quickly as its load rises, so extra weight reduces cornering grip per kg.</li>
          <li><strong>Aero and rolling resistance</strong> The same downforce is a smaller share of a heavier car’s weight. Rolling resistance force rises with mass.</li>
        </ul>
        <p>The model adds ballast at the centre of gravity, keeping the static front/rear percentage and yaw inertia fixed. The simulated driver shifts automatically.</p>
        {car.gripConfig.loadSensitivityExponent ? <p>The tyre’s force rises with load to the power of {(1 - car.gripConfig.loadSensitivityExponent).toFixed(3)}. {formulaOne ? "The slick tyre curve uses an estimated load sensitivity." : "This estimate uses a published passenger-car fit."} <a href={formulaOne ? "https://doi.org/10.1080/00423114.2015.1093150" : "https://doi.org/10.3390/app152212269"} target="_blank" rel="noreferrer">Tyre research ↗</a></p> : null}
        {!formulaOne && car.sourceUrl && <p><a href={car.sourceUrl} target="_blank" rel="noreferrer">Mazda specifications ↗</a></p>}
      </details>
    </section>
  );
}
