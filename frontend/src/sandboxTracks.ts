export type SandboxTrack = {
  id: string;
  name: string;
  file: string;
};

export const SANDBOX_TRACKS: readonly SandboxTrack[] = [
  { id: "silverstone-mapped", name: "Silverstone", file: "silverstone.json" },
  { id: "circle-r50", name: "Circle R50", file: "circle-r50.json" },
  { id: "oval-100x60", name: "Oval 100×60", file: "oval-100x60.json" },
  { id: "monaco-mapped", name: "Monaco", file: "monaco-mapped.json" },
];
