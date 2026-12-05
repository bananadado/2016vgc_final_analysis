// Gen 6 damage distributions via @smogon/calc (the Pokémon Showdown calculator).
// Reads a JSON array of requests on stdin, writes a JSON array of results on stdout.
//
// Request: {
//   attacker: {side: "wolfe"|"evans", name: "Kyogre-Primal", species?: "Rayquaza" (pre-Mega form),
//              ability?: override, boosts?: {atk: 2}, curHP?: 150},
//   defender: {side, name, boosts?, curHP?},
//   move: "Origin Pulse",
//   field?: {weather?: "Heavy Rain"|"Harsh Sunshine"|"Strong Winds", spread?: bool}
// }
// Result: {rolls: [16 ints], crit_rolls: [16 ints], defenderMaxHP, defenderHP, desc}
//
// Spread moves (Origin Pulse, Water Spout, Precipice Blades, Eruption) are given the
// 0.75x doubles modifier when they hit more than one target; set field.spread=false
// for the single-target case (e.g. one foe has fainted or Protected — note that in
// Gen 6 a Protect does NOT remove the 0.75x modifier, so spread stays true then).

const {calculate, Generations, Pokemon, Move, Field} = require('@smogon/calc');
const path = require('path');
const fs = require('fs');

const gen = Generations.get(6);
const teams = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'data', 'teams.json'), 'utf8'));

function mon(spec) {
  const set = teams[spec.side][spec.name];
  if (!set) throw new Error(`unknown mon ${spec.side}/${spec.name}`);
  const p = new Pokemon(gen, spec.species || spec.name, {
    level: 50,
    item: set.item,
    ability: spec.ability || set.ability,
    nature: set.nature,
    evs: set.evs,
    ivs: set.ivs || {},
    boosts: spec.boosts || {},
    status: spec.status || '',
  });
  if (spec.curHP !== undefined) p.originalCurHP = spec.curHP;
  return p;
}

function rolls(result) {
  const d = result.damage;
  if (typeof d === 'number') return Array(16).fill(d);
  if (Array.isArray(d[0])) return d[0].map((_, i) => d.reduce((s, h) => s + h[i], 0)); // multi-hit
  return d;
}

function run(req) {
  if (req.stats) {  // {stats: {side, name, species?}} -> level-50 stats of that set
    const p = mon(req.stats);
    return {maxHP: p.maxHP(), stats: p.stats, types: p.types};
  }
  const attacker = mon(req.attacker);
  const defender = mon(req.defender);
  const f = req.field || {};
  const spread = f.spread !== false;
  const field = new Field({
    gameType: spread ? 'Doubles' : 'Singles',
    weather: f.weather || undefined,
  });
  const move = new Move(gen, req.move, {isCrit: false});
  const res = calculate(gen, attacker, defender, move, field);
  const critMove = new Move(gen, req.move, {isCrit: true});
  const critRes = calculate(gen, attacker, defender, critMove, field);
  let desc = '';
  try { desc = res.desc(); } catch (e) { desc = '(no damage)'; }
  return {
    rolls: rolls(res),
    crit_rolls: rolls(critRes),
    defenderMaxHP: defender.maxHP(),
    defenderHP: defender.curHP(),
    desc,
  };
}

if (process.argv.includes('--serve')) {
  // Persistent mode for the game solvers: one JSON request per input line,
  // one JSON result per output line, so Python pays Node's start-up cost once.
  const rl = require('readline').createInterface({input: process.stdin});
  rl.on('line', line => {
    if (!line.trim()) return;
    let out;
    try { out = run(JSON.parse(line)); } catch (e) { out = {error: String(e && e.message || e)}; }
    process.stdout.write(JSON.stringify(out) + '\n');
  });
} else {
  let input = '';
  process.stdin.on('data', c => (input += c));
  process.stdin.on('end', () => {
    const reqs = JSON.parse(input);
    process.stdout.write(JSON.stringify(reqs.map(run)));
  });
}
