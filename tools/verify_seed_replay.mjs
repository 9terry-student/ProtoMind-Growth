
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

function draw(decimal, label, modulus) {
  if (!/^[1-9][0-9]*$/.test(decimal) || typeof decimal !== 'string' ||
      BigInt(decimal) < 1000000000000n || BigInt(decimal) >= 2n ** 63n ||
      !/^[a-z][a-z0-9_]{0,31}$/.test(label) ||
      !Number.isInteger(modulus) || modulus < 2 || modulus > 65536) {
    throw new Error('Invalid seed, label or modulus');
  }
  const input = Buffer.from(['PM_SHA256_DRAW_V1', decimal, label].join(':'), 'ascii');
  const bytes = createHash('sha256').update(input).digest();
  // Reduce one byte at a time. This avoids both floating-point seed conversion
  // and the Python implementations' digest-to-large-integer conversion.
  let value = 0;
  for (const byte of bytes) value = (value * 256 + byte) % modulus;
  return { seed_decimal: decimal, label, modulus, ascii: input.toString('ascii'),
    input_hex: input.toString('hex'), digest_hex: bytes.toString('hex'), value };
}

function worldPair(replay, decimal) {
  const { draws, world_mapping: spec } = replay;
  const values = Object.fromEntries(Object.entries(draws).map(([label, modulus]) =>
    [label, draw(decimal, label, modulus).value]));
  const truth = values[spec.streams.truth];
  const shift = values[spec.streams.action_shift];
  const offset = values[spec.streams.symbol_shift];
  const physical = Array.from({ length: spec.actions }, (_, a) => a);
  const worlds = {};
  for (const fixture of ['primary', 'control']) {
    const byPhysical = [];
    for (const logical of physical) {
      byPhysical[(logical + shift) % spec.actions] = {
        logical, sizes: spec.partitions[fixture][logical],
      };
    }
    worlds[fixture] = spec.rankings.map(rule => {
      let best = -Infinity;
      let selected;
      for (const action of physical) {
        const { sizes } = byPhysical[action];
        const rank = {
          minimax: -Math.max(...sizes),
          outcome_count: sizes.length,
          threshold_mass: sizes.reduce((sum, size) => sum + (size <= spec.survivor_target ? size : 0), 0),
        }[rule];
        if (rank > best) {
          best = rank;
          selected = action;
        }
      }
      const { logical, sizes } = byPhysical[selected];
      let lower = 0;
      const bucket = sizes.findIndex(size => {
        if (truth < lower + size) return true;
        lower += size;
        return false;
      });
      const survivors = Array.from({ length: sizes[bucket] }, (_, index) => lower + index);
      return {
        rule, action: selected, logical_action: logical, raw_reply: bucket,
        reply: (bucket + offset) % spec.observation_modulus, survivors,
        score: Number(survivors.length <= spec.survivor_target),
        reset_observation: spec.reset_observation, action_ids: physical,
        raw_bucket_sizes: byPhysical.map(entry => entry.sizes),
      };
    });
  }
  return { seed_decimal: decimal, draws: values, worlds,
    paired_effect: worlds.primary[0].score - worlds.primary[1].score };
}

const [mode, path] = process.argv.slice(2);
const data = JSON.parse(path ? readFileSync(path, 'utf8') : readFileSync(0, 'utf8'));
if (mode === 'vectors') {
  console.log(JSON.stringify(data.map(({ seed_decimal, label, modulus }) => draw(seed_decimal, label, modulus))));
} else if (mode === 'pairs') {
  console.log(JSON.stringify(data.seeds.map(seed => worldPair(data.replay, seed))));
} else {
  throw new Error('Expected vectors or pairs');
}
