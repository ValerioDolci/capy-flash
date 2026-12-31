import { Builder } from 'xeerpe';

const pattern = (build) => {
  const { backgroundImage, backgroundSize, backgroundRepeat } = build.toStyle();
  return { backgroundImage, backgroundSize, backgroundRepeat };
};

/** The surface of the pool. */
export const ripples = pattern(new Builder().waves({ color: '#ffffff', opacity: 0.16, size: '120px', spacing: '96px', amplitude: '5px', strokeWidth: '4px' }));

/** Tiles on the floor of the pool and around it. */
export const floor = pattern(new Builder().grid({ color: '#ffffff', size: '32px', opacity: 0.2 }));
export const deck = pattern(new Builder().grid({ color: '#0b6b6c', size: '64px', opacity: 0.1 }));

export const bob = new Builder().float({ duration: '6s' }).toStyle();
