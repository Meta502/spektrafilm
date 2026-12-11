#![cfg(test)]

use super::StochasticIdentity;

const BALANCED_GRAIN_EFFECT: u32 = 0x4752_4149;
const MULTIPLIER_0: u64 = 0xd251_1f53;
const MULTIPLIER_1: u64 = 0xcd9e_8d57;
const KEY_INCREMENT_0: u32 = 0x9e37_79b9;
const KEY_INCREMENT_1: u32 = 0xbb67_ae85;

fn philox(counter: [u32; 4], seed: [u32; 2]) -> [u32; 4] {
    let mut counter = counter;
    let mut key = seed;
    for _ in 0..10 {
        let product0 = MULTIPLIER_0.wrapping_mul(u64::from(counter[0]));
        let product1 = MULTIPLIER_1.wrapping_mul(u64::from(counter[2]));
        counter = [
            (product1 >> 32) as u32 ^ counter[1] ^ key[0],
            product1 as u32,
            (product0 >> 32) as u32 ^ counter[3] ^ key[1],
            product0 as u32,
        ];
        key = [
            key[0].wrapping_add(KEY_INCREMENT_0),
            key[1].wrapping_add(KEY_INCREMENT_1),
        ];
    }
    counter
}

pub(crate) fn random_u32(identity: StochasticIdentity, pixel: u32) -> u32 {
    let effect = match identity.effect {
        "grain" => BALANCED_GRAIN_EFFECT,
        _ => unreachable!("the stage registry validates stochastic effects"),
    };
    debug_assert_eq!(identity.draw >> 32, 0);
    let coordinates = ((identity.channel & 0xffff) << 16) | (identity.sublayer & 0xffff);
    let block = philox(
        [effect, coordinates, pixel, (identity.draw as u32) >> 2],
        [identity.seed as u32, (identity.seed >> 32) as u32],
    );
    block[(identity.draw & 3) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::StochasticIdentity;

    fn identity() -> StochasticIdentity {
        StochasticIdentity {
            effect: "grain",
            channel: 1,
            sublayer: 2,
            seed: 0x1234_5678_9abc_def0,
            draw: 7,
        }
    }

    #[test]
    fn absolute_pixel_keys_are_stable_across_tile_boundaries_and_execution_order() {
        let width = 131u32;
        let coordinates = [(0, 0), (127, 0), (128, 0), (127, 65), (128, 65)];
        let forward: Vec<_> = coordinates
            .into_iter()
            .map(|(x, y)| random_u32(identity(), y * width + x))
            .collect();
        let reverse: Vec<_> = coordinates
            .into_iter()
            .rev()
            .map(|(x, y)| ((x, y), random_u32(identity(), y * width + x)))
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|(_, value)| value)
            .collect();
        assert_eq!(forward, reverse);
        assert!(forward.iter().any(|value| *value != forward[0]));
        assert_ne!(
            random_u32(identity(), 65 * width + 127),
            random_u32(identity(), 64 * width + 128)
        );
        let mut changed_draw = identity();
        changed_draw.draw += 1;
        assert_ne!(random_u32(identity(), 32), random_u32(changed_draw, 32));
    }
}
