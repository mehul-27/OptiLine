import type { ReactNode } from "react";
import type { SandboxVehiclePreset } from "./sandboxSimulation";

export const carLabels: Record<string, string> = {
  "mazda-mx5-2024-sport": "MX-5",
  "toyota-gr86-6mt": "GR86",
  "porsche-911-gt3-rs-992": "GT3 RS",
  "red-bull-rb19-2023": "RB19",
};

function ModelDetails({ car }: { car: SandboxVehiclePreset }) {
  const powertrain = car.powertrainConfig;
  const aero = car.downforceConfig;
  const load = 0.5 * aero.airDensityKgM3 * aero.coefficientAreaM2 * (200 / 3.6) ** 2;
  const torque = Math.max(...powertrain.torqueCurve.map(sample => sample.torqueNm));
  const drag = car.roadLoadConfig.dragCoefficient * car.roadLoadConfig.frontalAreaM2;
  return <details className="mass-explainer">
    <summary>{carLabels[car.carId] ?? car.name} model assumptions</summary>
    <dl className="vehicle-facts">
      <div><dt>Peak model torque</dt><dd>{Math.round(torque)} Nm</dd></div>
      <div><dt>Shift up</dt><dd>{powertrain.shiftUpRpm.toLocaleString("en-US")} rpm</dd></div>
      <div><dt>Reference grip</dt><dd>{car.defaultGripMu.toFixed(2)}</dd></div>
      <div><dt>Effective drag area</dt><dd>{drag.toFixed(2)} m²</dd></div>
      <div><dt>Downforce at 200 km/h</dt><dd>{(load / 1000).toFixed(2)} kN</dd></div>
    </dl>
    <p>These are the starting settings. Tyre grip, weight distribution, braking limits and the torque between published engine speeds are estimates. The simulator shifts automatically.</p>
    {car.carId === "porsche-911-gt3-rs-992" && <p>Downforce follows speed squared using <a href="https://newsroom.porsche.com/en/2022/products/porsche-911-gt3-rs-world-premiere-29177.html" target="_blank" rel="noreferrer">Porsche’s 200 km/h figure ↗</a>. Wing angle stays fixed throughout the lap. Estimated drivetrain losses are calibrated to top speed.</p>}
    {car.carId === "toyota-gr86-6mt" && <p>The model uses the lightest UK kerb weight and assumes zero net lift. Effective drag includes estimated losses to match Toyota’s top speed.</p>}
    <p><a href={car.sourceUrl} target="_blank" rel="noreferrer">Manufacturer specifications ↗</a></p>
  </details>;
}

export function powerToWeight(powerKw: number, massKg: number): string {
  return `${(1000 * powerKw / massKg).toFixed(1)}\u00a0kW/t`;
}

export function VehicleProfile({ car, selection }: { car: SandboxVehiclePreset; selection: ReactNode }) {
  const mass = Math.round(car.dynamicVehicle.massKg);
  const frontPercent = Math.round(100 * car.gripConfig.frontStaticLoadFraction);
  const formulaOne = car.carId === "red-bull-rb19-2023";
  const gt3 = car.carId === "porsche-911-gt3-rs-992";
  const gr86 = car.carId === "toyota-gr86-6mt";
  const source = formulaOne ? "FIA timing" : gt3 ? "Porsche" : gr86 ? "Toyota" : "Mazda UK";
  return (
    <section className="vehicle-profile" aria-labelledby="vehicle-name">
      <header>
        <div><span className="vehicle-kicker">Test car</span><h2 id="vehicle-name">{car.name}</h2></div>
        {selection}
      </header>
      <dl className="vehicle-facts">
        <div><dt>{formulaOne ? "Minimum mass without fuel" : gt3 ? "Unladen mass (DIN)" : "Curb mass"}</dt><dd>{mass.toLocaleString("en-US")}&nbsp;kg</dd></div>
        <div><dt>{formulaOne ? "Estimated peak system power" : "Peak engine power"}</dt><dd>{Math.round(car.peakPowerKw)}&nbsp;kW</dd></div>
        <div><dt>{formulaOne || gt3 || gr86 ? "Estimated static weight split" : "Static weight split"}</dt><dd>{frontPercent}% front · {100 - frontPercent}% rear</dd></div>
        {car.referenceTopSpeedMps !== undefined && <div><dt>{formulaOne ? "Silverstone qualifying speed trap" : gt3 || gr86 ? "Top speed reference" : "2.0 roadster top speed reference"}</dt>
          <dd>{formulaOne ? (car.referenceTopSpeedMps * 3.6).toFixed(1) : Math.round(car.referenceTopSpeedMps * 3.6)}&nbsp;km/h{car.referenceTopSpeedSourceUrl && <> · <a href={car.referenceTopSpeedSourceUrl} target="_blank" rel="noreferrer">{source} ↗</a></>}</dd>
        </div>}
        {formulaOne && <div><dt>Silverstone qualifying pole</dt><dd>1:26.720 · <a href="https://www.fia.com/events/fia-formula-one-world-championship/season-2023/british-grand-prix/qualifying-classification" target="_blank" rel="noreferrer">FIA timing ↗</a></dd></div>}
      </dl>
      {gt3 && <p className="vehicle-model-note">Rear-mounted 4.0-litre flat-six · 7-speed PDK · Rear-wheel drive · High downforce</p>}
      {gr86 && <p className="vehicle-model-note">Front-mounted 2.4-litre flat-four · 6-speed manual · Rear-wheel drive</p>}
      {(gt3 || gr86) && <ModelDetails car={car} />}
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
        {car.gripConfig.loadSensitivityExponent ? <p>The tyre’s force rises with load to the power of {(1 - car.gripConfig.loadSensitivityExponent).toFixed(3)}. {formulaOne || gt3 || gr86 ? "The tyre curve uses an estimated load sensitivity." : "This estimate uses a published passenger-car fit."} <a href={car.tyreLoadSensitivitySourceUrl ?? (formulaOne || gt3 || gr86 ? "https://doi.org/10.1080/00423114.2015.1093150" : "https://doi.org/10.3390/app152212269")} target="_blank" rel="noreferrer">Tyre research ↗</a></p> : null}
        {!formulaOne && !gt3 && !gr86 && car.sourceUrl && <p><a href={car.sourceUrl} target="_blank" rel="noreferrer">Mazda specifications ↗</a></p>}
      </details>
    </section>
  );
}
