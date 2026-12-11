export type SandboxTrack = {
  id: string;
  name: string;
  venue: string;
  country: string;
  round?: number;
  file?: string;
};

const calendar = [
  ["australia", "Albert Park", "Melbourne", "Australia"],
  ["china", "Shanghai", "Shanghai International Circuit", "China"],
  ["japan", "Suzuka", "Suzuka Circuit", "Japan"],
  ["miami", "Miami", "Miami International Autodrome", "United States"],
  ["canada", "Montréal", "Circuit Gilles Villeneuve", "Canada"],
  ["monaco-mapped", "Monaco", "Monte Carlo", "Monaco", "monaco-mapped.json"],
  ["barcelona", "Barcelona", "Circuit de Barcelona-Catalunya", "Spain"],
  ["austria", "Red Bull Ring", "Spielberg", "Austria"],
  ["silverstone-mapped", "Silverstone", "Silverstone Circuit", "Great Britain", "silverstone.json"],
  ["belgium", "Spa", "Spa-Francorchamps", "Belgium"],
  ["hungary", "Hungaroring", "Budapest", "Hungary"],
  ["netherlands", "Zandvoort", "Circuit Zandvoort", "Netherlands"],
  ["italy", "Monza", "Autodromo Nazionale Monza", "Italy"],
  ["madrid", "Madrid", "Madring", "Spain"],
  ["azerbaijan", "Baku", "Baku City Circuit", "Azerbaijan"],
  ["malaysia", "Sepang", "Bahrain GP · Sepang International Circuit", "Malaysia"],
  ["singapore", "Marina Bay", "Marina Bay Street Circuit", "Singapore"],
  ["united-states", "Austin", "Circuit of the Americas", "United States"],
  ["mexico", "Mexico City", "Autódromo Hermanos Rodríguez", "Mexico"],
  ["sao-paulo", "Interlagos", "São Paulo · José Carlos Pace", "Brazil"],
  ["las-vegas", "Las Vegas", "Las Vegas Strip Circuit", "United States"],
  ["qatar", "Lusail", "Lusail International Circuit", "Qatar"],
  ["abu-dhabi", "Yas Marina", "Abu Dhabi", "United Arab Emirates"],
];

export const SANDBOX_TRACKS: readonly SandboxTrack[] = [
  ...calendar.map(([id, name, venue, country, file], index) => ({ id, name, venue, country, file, round: index + 1 })),
  { id: "bahrain", name: "Sakhir", venue: "Bahrain International Circuit", country: "Bahrain" },
  { id: "saudi-arabia", name: "Jeddah", venue: "Jeddah Corniche Circuit", country: "Saudi Arabia" },
  { id: "circle-r50", name: "Circle R50", venue: "Constant radius", country: "Test course", file: "circle-r50.json" },
  { id: "oval-100x60", name: "Oval 100×60", venue: "Straights and bends", country: "Test course", file: "oval-100x60.json" },
];

export const DEFAULT_TRACK = SANDBOX_TRACKS.find(track => track.id === "silverstone-mapped")!;
