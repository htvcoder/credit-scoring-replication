import fs from "fs";
import path from "path";
import { parse } from "yaml";

const websiteRoot = process.cwd();
const repoRoot = path.resolve(websiteRoot, "..");
const forbiddenPatterns = [
  /data[\\/](raw|processed)/i,
  /[A-Z]:\\/,
  /(^|[\\/])\.env(\.|$)/i,
  /api[_-]?key/i,
  /credential/i,
  /client_secret/i,
  /AUC\s*[:=]\s*0\.\d+/i,
  /Brier\s*[:=]\s*0\.\d+/i,
  /XGBoost\s+(đứng đầu|tốt nhất|thắng)/i,
];

function read(filePath) {
  return fs.readFileSync(filePath, "utf8");
}

function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      return walk(fullPath);
    }

    return fullPath;
  });
}

function fail(message) {
  console.error(message);
  process.exitCode = 1;
}

const progress = parse(read(path.join(websiteRoot, "content", "progress.yaml")));
const paper = parse(read(path.join(websiteRoot, "content", "paper.yaml")));
const publicDatasets = JSON.parse(read(path.join(websiteRoot, "content", "datasets.public.json")));
const phase0 = progress.phases.find((phase) => phase.id === "Phase 0");
const phase1 = progress.phases.find((phase) => phase.id === "Phase 1");
const phase2 = progress.phases.find((phase) => phase.id === "Phase 2");
const phase3 = progress.phases.find((phase) => phase.id === "Phase 3");
const phase4 = progress.phases.find((phase) => phase.id === "Phase 4");
const phase5 = progress.phases.find((phase) => phase.id === "Phase 5");
const phase6 = progress.phases.find((phase) => phase.id === "Phase 6");
const phase7 = progress.phases.find((phase) => phase.id === "Phase 7");
const allowedStatuses = new Set(["planned", "next", "in_progress", "completed", "blocked", "deferred"]);
const expectedPhaseOrder = Array.from({ length: 12 }, (_, index) => `Phase ${index}`);

function validateCheckpointProgress(phase) {
  const checkpoints = (phase.checkpoints || []).filter((checkpoint) => typeof checkpoint === "object");
  if (!checkpoints.length) return;
  const states = checkpoints.map((checkpoint) => checkpoint.status);
  const firstActive = states.findIndex((state) => state !== "completed");
  if (states.slice(0, firstActive < 0 ? states.length : firstActive).some((state) => state !== "completed")) {
    fail(`${phase.id} checkpoints must complete in order.`);
  }
  if (phase.status === "next" && states.some((state) => state === "completed" || state === "in_progress")) {
    fail(`${phase.id} cannot be Next after a checkpoint has started.`);
  }
  if (phase.status === "in_progress" && !states.some((state) => state === "completed" || state === "in_progress")) {
    fail(`${phase.id} In Progress requires checkpoint progress.`);
  }
  if (phase.status === "completed" && states.some((state) => state !== "completed")) {
    fail(`${phase.id} cannot be Completed while checkpoints remain unfinished.`);
  }
}

if (phase0?.status !== "completed") {
  fail("Phase 0 must be Completed.");
}

if (phase1?.status !== "completed") {
  fail("Phase 1 must be Completed after production rollback verification passed.");
}

if (phase2?.status !== "completed") {
  fail("Phase 2 must be Completed after P2A/P2B/P2C acceptance passed.");
}

if (phase3?.status !== "completed") {
  fail("Phase 3 must be marked Completed after P3A/P3B/P3C acceptance passed.");
}

if (phase3?.tag !== "p3-leakage-safe-preprocessing-complete") {
  fail("Phase 3 tag must be p3-leakage-safe-preprocessing-complete.");
}

if (!["next", "in_progress", "completed"].includes(phase4?.status)) {
  fail("Phase 4 must be marked Next, In progress, or Completed after Phase 3 completion.");
}

if (
  progress.project?.last_completed_phase !== 6 ||
  progress.project?.current_phase !== 7 ||
  progress.project?.next_phase !== 7
) {
  fail("Project pointers must identify Phase 6 as completed and Phase 7 as next.");
}

if (phase5?.status !== "completed" || phase6?.status !== "completed" || !["next", "in_progress"].includes(phase7?.status)) {
  fail("Phase 5 and Phase 6 must be Completed, and Phase 7 must be Next or In Progress.");
}

const homepageSummary = progress.project?.current_status_summary;
if (typeof homepageSummary !== "string" || !homepageSummary.trim()) {
  fail("project.current_status_summary is required for homepage and roadmap status copy.");
} else {
  if (!/P7C\.7C\.3A is repository-frozen.*P7C\.7C\.3B0 is contract-frozen.*READY_FOR_3B_IMPLEMENTATION.*P7C\.7C\.3B is next.*Canonical scientific execution has not started.*NO-GO\/unauthorized.*outer refits remain non-executable.*no scientific results exist/i.test(homepageSummary)) {
    fail("Homepage status summary must state the 3A/3B0 closure, 3B-next milestone, and unauthorized no-scientific-results boundary.");
  }
}

const p7c7c2a = (phase7?.checkpoints || []).find((checkpoint) => checkpoint.id === "P7C.7C.2A");
if (
  p7c7c2a?.status !== "completed" ||
  p7c7c2a?.evidence?.validation?.canonical_membership_materialization !== "PASS" ||
  p7c7c2a?.evidence?.validation?.post_materialization_validation !== "PASS" ||
  p7c7c2a?.evidence?.validation?.binding_manifest_generation !== "PASS" ||
  p7c7c2a?.evidence?.validation?.binding_manifest_validation !== "PASS" ||
  p7c7c2a?.evidence?.cardinalities?.resolved_inner_logical_fits !== 54000 ||
  p7c7c2a?.evidence?.cardinalities?.executable_outer_refits !== 0 ||
  p7c7c2a?.evidence?.control_state?.canonical_scientific_execution_authorized !== false
) {
  fail("P7C.7C.2A must retain the accepted M2 evidence boundary and unauthorized scientific-execution state.");
}

const p7c7c3a = (phase7?.checkpoints || []).find((checkpoint) => checkpoint.id === "P7C.7C.3A");
const p7c7c3b0 = (phase7?.checkpoints || []).find((checkpoint) => checkpoint.id === "P7C.7C.3B0");
const p7c7c3b = (phase7?.checkpoints || []).find((checkpoint) => checkpoint.id === "P7C.7C.3B");
const p7c7c3 = (phase7?.checkpoints || []).find((checkpoint) => checkpoint.id === "P7C.7C.3");
if (
  p7c7c3a?.status !== "completed" ||
  p7c7c3a?.evidence?.closure !== "repository_frozen" ||
  p7c7c3a?.evidence?.frozen_commit !== "28108ac4221b9ece1efb868d5b5b880181278c3e" ||
  p7c7c3a?.evidence?.merged_on_main !== true ||
  p7c7c3a?.evidence?.certifications?.windows !== "certified" ||
  p7c7c3a?.evidence?.certifications?.linux !== "certified" ||
  p7c7c3b0?.status !== "completed" ||
  p7c7c3b0?.evidence?.closure !== "contract_frozen" ||
  p7c7c3b0?.evidence?.frozen_commit !== "ec8d6d078b6d0ac7c19554d9be7447cbd88ba963" ||
  p7c7c3b0?.evidence?.merged_on_main !== true ||
  p7c7c3b0?.evidence?.audit_verdict !== "READY_FOR_3B_IMPLEMENTATION" ||
  p7c7c3b0?.evidence?.certification?.linux !== "certified" ||
  p7c7c3b?.status !== "next" ||
  p7c7c3?.status !== "blocked"
) {
  fail("P7C.7C.3 closure must record frozen 3A, frozen READY_FOR_3B_IMPLEMENTATION 3B0, 3B next, and blocked P7C.7C.3.");
}

if (progress.phases.length !== expectedPhaseOrder.length) {
  fail(`Progress content must contain ${expectedPhaseOrder.length} phases.`);
}

for (const [index, expectedId] of expectedPhaseOrder.entries()) {
  if (progress.phases[index]?.id !== expectedId) {
    fail(`Progress phase order changed at index ${index}: expected ${expectedId}.`);
  }
}

for (const phase of progress.phases) {
  if (!allowedStatuses.has(phase.status)) {
    fail(`${phase.id} has invalid status: ${phase.status}`);
  }

  if (!phase.summary?.trim()) {
    fail(`${phase.id} summary must not be empty.`);
  }

  if (/^\s*Chưa triển khai\.?\s*$/i.test(phase.summary)) {
    fail(`${phase.id} must not use only "Chưa triển khai" as summary.`);
  }

  if (!Array.isArray(phase.tasks) || phase.tasks.length < 2) {
    fail(`${phase.id} tasks must contain at least 2 items.`);
  }

  if (!Array.isArray(phase.deliverables) || phase.deliverables.length < 1) {
    fail(`${phase.id} deliverables must contain at least 1 item.`);
  }
  validateCheckpointProgress(phase);
}

for (const phase of progress.phases.slice(5)) {
  if (phase.id === "Phase 5" && phase4?.status === "completed") {
    if (!["next", "in_progress", "completed"].includes(phase.status)) {
      fail("Phase 5 must be Next, In progress, or Completed after Phase 4 completion.");
    }
    continue;
  }
  if (phase.id === "Phase 6" && phase5?.status === "completed") {
    if (!["next", "in_progress", "completed"].includes(phase.status)) {
      fail("Phase 6 must be Next, In Progress, or Completed after Phase 5 completion.");
    }
    continue;
  }
  if (phase.id === "Phase 7" && phase6?.status === "completed") {
    if (!["next", "in_progress"].includes(phase.status)) {
      fail("Phase 7 must be Next or In Progress after Phase 6 completion.");
    }
    continue;
  }
  if (phase.status !== "planned") {
    fail(`${phase.id} must remain Planned until implementation evidence exists.`);
  }
}

const requiredPaperFields = [
  "title",
  "authors",
  "year",
  "publication",
  "doi",
  "main_objective",
  "reported_findings",
];

for (const field of requiredPaperFields) {
  if (!paper[field] || (Array.isArray(paper[field]) && paper[field].length === 0)) {
    fail(`Missing required paper content field: ${field}`);
  }
}

const registryPath = path.join(repoRoot, "data", "datasets.yaml");
const registry = fs.existsSync(registryPath) ? parse(read(registryPath)) : null;
const requiredDatasetIds = ["ac", "gc", "hmeq", "th02", "tc", "gmc"];
for (const id of requiredDatasetIds) {
  const publicDataset = publicDatasets.find((dataset) => dataset.id === id.toUpperCase());
  if (!publicDataset) {
    fail(`Missing public dataset entry: ${id}`);
  }

  if (!publicDataset?.rows || !publicDataset?.inputCount || !publicDataset?.targetColumn) {
    fail(`Dataset ${id} is missing public shape metadata.`);
  }

  if (registry) {
    const dataset = registry.datasets?.[id];
    if (!dataset) {
      fail(`Missing dataset registry entry: ${id}`);
      continue;
    }

    if (
      publicDataset.rows !== dataset.expected.rows ||
      publicDataset.inputCount !== dataset.expected.input_count ||
      publicDataset.defaultRate !== dataset.expected.default_rate ||
      publicDataset.targetColumn !== dataset.target.column
    ) {
      fail(`Public dataset metadata is out of sync with data/datasets.yaml: ${id}`);
    }
  }
}

const scannedFiles = [
  ...walk(path.join(websiteRoot, "content")),
  ...walk(path.join(websiteRoot, "app")),
  ...walk(path.join(websiteRoot, "components")),
  ...walk(path.join(websiteRoot, "lib")),
].filter((filePath) => /\.(md|ya?ml|tsx?|css)$/.test(filePath));

const appRoutes = walk(path.join(websiteRoot, "app"))
  .filter((filePath) => path.basename(filePath) === "page.tsx")
  .map((filePath) =>
    path
      .relative(path.join(websiteRoot, "app"), path.dirname(filePath))
      .replaceAll("\\", "/"),
  );

if (appRoutes.includes("tai-lap")) {
  fail("Public route /tai-lap must not exist.");
}

for (const filePath of scannedFiles) {
  const relativePath = path.relative(websiteRoot, filePath);
  const text = read(filePath);

  for (const pattern of forbiddenPatterns) {
    if (pattern.test(text)) {
      fail(`Forbidden public content pattern ${pattern} found in ${relativePath}`);
    }
  }

  if (/href=["'{`]\/tai-lap\/?/.test(text) || />\s*Tái lập\s*</.test(text)) {
    fail(`Removed public route still referenced in ${relativePath}`);
  }
}

if (!process.exitCode) {
  console.log("content validation passed");
}
