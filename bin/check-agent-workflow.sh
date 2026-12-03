#!/usr/bin/env bash
# Credential-free validation of the agent harness: one canonical source (.agents/ + AGENTS.md),
# thin host adapters, shared hook rules, and anti-duplication guards. Structure only: it runs no hooks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for helper in bin/diff.sh bin/check-agent-workflow.sh; do
  bash -n "$helper"
done

node --input-type=module <<'NODE'
import assert from 'node:assert/strict';
import { existsSync, lstatSync, readFileSync, readdirSync, readlinkSync, realpathSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import path from 'node:path';

const read = (file) => readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
const lineCount = (file) => read(file).replace(/\n$/, '').split('\n').length;
// Regular files only: symlinks (the intentional .claude/skills link) are never followed.
const walk = (dir) => (existsSync(dir) ? readdirSync(dir, { withFileTypes: true }) : []).flatMap((entry) => {
  const file = `${dir}/${entry.name}`;
  return entry.isDirectory() ? walk(file) : entry.isFile() ? [file] : [];
});
const frontmatter = (file) => {
  const match = read(file).match(/^---\n([\s\S]*?)\n---\n/);
  assert.ok(match, `${file}: missing YAML frontmatter`);
  const fm = match[1];
  for (const line of fm.split('\n')) {
    const kv = line.match(/^([a-zA-Z0-9_-]+):\s+(.+)$/);
    if (!kv) continue;
    const val = kv[2].trim();
    const quoted = (val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"));
    if (!quoted && !val.startsWith('[') && !val.startsWith('{') && !/^[>|]/.test(val)) {
      assert.equal(val.includes(': '), false, `${file}: unquoted ": " in YAML scalar ${kv[1]} (quote the value)`);
    }
  }
  return fm;
};
const field = (fm, key) => {
  const raw = fm.match(new RegExp(`^${key}: (.+)$`, 'm'))?.[1]?.trim();
  return raw && raw.startsWith('"') && raw.endsWith('"') ? raw.slice(1, -1) : raw;
};

const hookFiles = ['.agents/lib/doc-reminder-rules.mjs', '.agents/hooks/doc-reminder.mjs', '.agents/hooks/safety-gate.mjs',
  '.claude/hooks/doc-reminder.mjs', '.cursor/hooks/doc-reminder.mjs', '.opencode/plugins/doc-reminder/index.mjs'];
for (const file of hookFiles) {
  execFileSync('node', ['--check', file]);
}

// --- Entry points: AGENTS.md is the only root rulebook; CLAUDE.md just imports it.
assert.ok(lineCount('AGENTS.md') <= 160, `AGENTS.md must stay <= 160 lines (is ${lineCount('AGENTS.md')})`);
assert.equal(read('CLAUDE.md').trim(), '@AGENTS.md', 'CLAUDE.md must be exactly @AGENTS.md');
for (const gone of ['.agents/skills.json', '.agents/commands', '.agents/workflows', '.opencode/skills', '.cursor/skills', '.cursor/commands', '.claude/commands']) {
  assert.equal(existsSync(gone), false, `${gone} must not exist (single canonical owner)`);
}

// --- Skills: valid, unique, and canonical in .agents/skills only.
const skillRoots = ['.agents', '.opencode', '.claude', '.cursor'];
const skillFiles = skillRoots.flatMap(walk).filter((file) => file.endsWith('/SKILL.md'));
const names = new Map();
for (const file of skillFiles) {
  assert.ok(file.startsWith('.agents/skills/'), `${file}: skills live only in .agents/skills`);
  const fm = frontmatter(file);
  const dir = file.split('/').at(-2);
  assert.equal(field(fm, 'name'), dir, `${file}: name must equal its directory`);
  assert.match(field(fm, 'description') ?? '', /^.{20,300}$/, `${file}: needs a one-sentence description (20-300 chars)`);
  assert.equal(names.has(dir), false, `duplicate skill name ${dir}: ${names.get(dir)} and ${file}`);
  names.set(dir, file);
}
const required = ['adr-writer', 'diagnosing-bugs', 'grill-me-with-doc', 'implementation-planner', 'pr-prep', 'review-guide',
  'design', 'implement', 'onboard', 'plan', 'ship'];
assert.deepEqual([...names.keys()].sort(), [...required].sort(), 'unexpected or missing skills');

const claudeSkills = '.claude/skills';
const link = lstatSync(claudeSkills, { throwIfNoEntry: false });
assert.ok(link, '.claude/skills must exist as a symlink to ../.agents/skills');
if (link.isSymbolicLink()) {
  assert.equal(readlinkSync(claudeSkills), '../.agents/skills', '.claude/skills must be a relative symlink to ../.agents/skills');
  assert.equal(realpathSync(claudeSkills), realpathSync('.agents/skills'), '.claude/skills must resolve to .agents/skills');
} else {
  // Git on Windows without core.symlinks writes the link target as a one-line file.
  assert.ok(link.isFile() && read(claudeSkills).trim() === '../.agents/skills', '.claude/skills must be a symlink to ../.agents/skills');
}
if (existsSync('.git')) {
  const tracked = execFileSync('git', ['ls-files', '-s', claudeSkills], { encoding: 'utf8' }).trim();
  assert.match(tracked, /^120000 /, '.claude/skills must be tracked as a symlink (mode 120000)');
}

// --- Cursor rules: glob-scoped pointers only (no always-on prose, no skill mirrors).
for (const file of walk('.cursor/rules')) {
  assert.ok(file.endsWith('.mdc') && !names.has(path.basename(file, '.mdc')), `${file}: mirrors a skill`);
  assert.match(frontmatter(file), /^globs: \S+/m, `${file}: Cursor rules must be glob-scoped`);
  assert.ok(lineCount(file) <= 15, `${file}: keep Cursor rules <= 15 lines`);
}

// --- Role playbooks are canonical; every host adapter is a thin pointer to them.
const roles = ['explorer', 'implementer', 'reviewer'];
for (const role of roles) {
  const file = `.agents/roles/${role}.md`;
  assert.ok(read(file).trim().length > 200, `${file}: must be non-empty`);
  assert.ok(lineCount(file) <= 100, `${file}: keep role playbooks <= 100 lines`);
  for (const host of ['.opencode', '.claude', '.cursor', '.agents']) {
    const adapter = `${host}/agents/${role}.md`;
    const text = read(adapter);
    const body = text.replace(/^---\n[\s\S]*?\n---\n/, '');
    assert.ok(lineCount(adapter) <= 40, `${adapter}: adapters must stay <= 40 lines (is ${lineCount(adapter)})`);
    assert.ok(body.trim().split('\n').length <= 12, `${adapter}: adapter body must be a short pointer`);
    assert.ok(body.includes(`.agents/roles/${role}.md`) && body.includes('AGENTS.md'), `${adapter}: must point at AGENTS.md and its role playbook`);
    const fm = frontmatter(adapter);
    if (host === '.opencode') {
      assert.match(fm, /^mode: subagent$/m, adapter);
      assert.doesNotMatch(fm, /^(?:model|name|tools|readonly):/m, `${adapter}: OpenCode V2 roles carry no model/name/tools`);
    } else {
      assert.match(fm, /^model: inherit$/m, adapter);
      assert.equal(field(fm, 'name'), role, adapter);
    }
  }
}

// --- OpenCode permissions, command wrappers, and opencode.json approval rules.
const rulesOf = (file) => {
  const fm = read(file).match(/^---\n([\s\S]*?)\n---\n/)?.[1] ?? '';
  return [...fm.matchAll(/\{action: "?([^",}]+)"?, resource: "([^"]*)", effect: (allow|ask|deny)\}/g)]
    .map(([, action, resource, effect]) => ({ action, resource, effect }));
};
const hasRule = (rules, action, resource, effect) => rules.some((r) => r.action === action && r.resource === resource && r.effect === effect);
for (const role of ['explorer', 'reviewer']) {
  const file = `.opencode/agents/${role}.md`;
  const rules = rulesOf(file);
  assert.ok(hasRule(rules.slice(0, 1), '*', '*', 'deny'), `${file}: read-only role must start from deny-all`);
  assert.ok(hasRule(rules, 'read', '*.env', 'ask') && hasRule(rules, 'read', '*.env.*', 'ask'), `${file}: .env reads must ask`);
  assert.ok(hasRule(rules, 'shell', '*', 'ask'), `${file}: unlisted shell commands must ask`);
  for (const command of ['cat', 'head', 'tail', 'wc']) {
    assert.equal(rules.some((r) => r.resource.startsWith(`${command} `) && r.effect === 'allow'), false,
      `${file}: must not allow ${command}; it bypasses the .env read prompt`);
  }
}
assert.ok(hasRule(rulesOf('.opencode/agents/explorer.md'), 'shell', 'rg *.env*', 'deny'), 'explorer must deny rg against .env paths');
assert.ok(hasRule(rulesOf('.opencode/agents/explorer.md'), 'shell', 'rg *--hidden*', 'deny'), 'explorer must deny rg --hidden');
const ocReviewer = rulesOf('.opencode/agents/reviewer.md');
assert.ok(hasRule(ocReviewer, 'external_directory', '*', 'ask'), 'reviewer must ask before reading outside the repository');
for (const command of ['git push', 'git merge', 'git rebase', 'git reset', 'git clean', 'git commit', 'git checkout', 'git restore', 'git stash', 'uv publish', 'rm']) {
  assert.ok(hasRule(ocReviewer, 'shell', `${command} *`, 'deny'), `reviewer must deny ${command}`);
}
assert.ok(hasRule(rulesOf('.opencode/agents/implementer.md'), 'subagent', '*', 'deny'), 'implementer must not launch subagents');

const ocCommands = readdirSync('.opencode/commands').map((file) => file.replace(/\.md$/, '')).sort();
assert.deepEqual(ocCommands, ['design', 'implement', 'onboard', 'plan', 'review-guide', 'ship'], 'OpenCode must expose the full command set');
for (const name of ocCommands) {
  const text = read(`.opencode/commands/${name}.md`);
  assert.match(text, /^---\ndescription: .+\n---\n/, `${name}: command needs a description`);
  assert.ok(text.includes(`.agents/skills/${name}/SKILL.md`) && names.has(name), `${name}: must point at its canonical skill`);
  assert.ok(lineCount(`.opencode/commands/${name}.md`) <= 8, `${name}: commands are wrappers, not copies`);
}

const ocConfig = JSON.parse(read('opencode.json'));
assert.equal(ocConfig.$schema, 'https://opencode.ai/config.json');
const asks = new Set(ocConfig.permissions.filter((rule) => rule.effect === 'ask').map((rule) => rule.resource));
for (const pattern of ['git push *', 'git merge *', 'git reset --hard *', 'gh pr merge *', '*compose*down*-v*', '*make*reset*', 'uv publish*']) {
  assert.ok(asks.has(pattern), `opencode.json: missing ask rule for ${pattern}`);
}

// --- No verbatim prose repeated across canonical docs and skills.
const proseFiles = ['AGENTS.md', 'README.md', 'docs/project-context.md', 'docs/work/README.md',
  ...walk('.agents/roles'), ...walk('.agents/skills'), '.agents/README.md']
  .filter((file) => file.endsWith('.md'));
const seen = new Map();
for (const file of proseFiles) {
  for (const raw of read(file).split('\n')) {
    const line = raw.trim();
    if (line.length < 80 || line.startsWith('description:') || line.startsWith('|') || line.startsWith('```')) continue;
    assert.ok(!seen.has(line) || seen.get(line) === file, `duplicated prose in ${seen.get(line)} and ${file}: ${line.slice(0, 70)}...`);
    seen.set(line, file);
  }
}

// --- Hook wiring: every configured launcher resolves to a thin adapter over the shared rules.
const claude = JSON.parse(read('.claude/settings.json'));
const cursor = JSON.parse(read('.cursor/hooks.json'));
const agy = JSON.parse(read('.agents/hooks.json'));
const claudeHook = claude.hooks.Stop[0].hooks[0];
assert.equal(claudeHook.command, 'node');
assert.deepEqual(claudeHook.args, ['${CLAUDE_PROJECT_DIR}/.claude/hooks/doc-reminder.mjs']);
assert.equal(cursor.hooks.stop[0].command, 'node .cursor/hooks/doc-reminder.mjs');
assert.equal(cursor.hooks.stop[0].loop_limit, 2);
const agyReminder = agy['felops-doc-reminder'].PreInvocation[0];
assert.equal(agyReminder.command, 'node hooks/doc-reminder.mjs');
const agyGate = agy['felops-safety'].PreToolUse[0].hooks[0];
assert.equal(agyGate.command, 'node hooks/safety-gate.mjs');
for (const file of ['.agents/hooks/doc-reminder.mjs', '.claude/hooks/doc-reminder.mjs', '.cursor/hooks/doc-reminder.mjs', '.opencode/plugins/doc-reminder/index.mjs']) {
  const text = read(file);
  assert.match(text, /doc-reminder-rules\.mjs/, `${file}: must import the shared rules`);
  assert.doesNotMatch(text, /execFileSync|startsWith|docs\//, `${file}: no duplicated rules or git plumbing`);
  assert.ok(lineCount(file) <= 40, `${file}: keep hook adapters <= 40 lines`);
}

// --- Harness files must be tracked by git, not merely present in this checkout
// (the repo's Python .gitignore ignores every lib/ directory, for example).
if (existsSync('.git')) {
  const trackedFiles = new Set(execFileSync('git', ['ls-files', '-z'], { encoding: 'utf8' }).split('\0'));
  const needed = ['AGENTS.md', 'CLAUDE.md', 'opencode.json', '.agents/README.md', '.agents/hooks.json', '.claude/settings.json',
    '.cursor/hooks.json', ...hookFiles, ...skillFiles,
    ...roles.flatMap((role) => ['.agents/roles', '.agents/agents', '.claude/agents', '.cursor/agents', '.opencode/agents'].map((dir) => `${dir}/${role}.md`)),
    ...ocCommands.map((name) => `.opencode/commands/${name}.md`)];
  const untracked = needed.filter((file) => !trackedFiles.has(file));
  assert.deepEqual(untracked, [], `harness files are not tracked by git (check .gitignore): ${untracked.join(', ')}`);
}

console.log('Agent harness: canonical layout, thin adapters, hook wiring and tracked files passed.');
NODE
