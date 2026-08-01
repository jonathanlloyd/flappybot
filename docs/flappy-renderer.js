const clamp = (value, min, max) => {
  if (value > max) {
    return max;
  } else if (value < min) {
    return min;
  } else {
    return value;
  }
};

// Bird tilt driven by vertical velocity: nose up climbing, nose down falling.
const ROTATION_UP = -0.5; // radians, cap when climbing hard (~-29deg)
const ROTATION_DOWN = 1.5; // radians, cap when falling hard (~86deg)
const ROTATION_PER_VEL = 5; // radians of tilt per unit of birdVel

// Floor strip height as a fraction of canvas height; tile width is derived
// from the sprite's aspect ratio so tiles don't look stretched.
const FLOOR_HEIGHT_FRACTION = 0.12;

export default class FlappyRenderer {
  static SPRITE_MAP = {
    background: {
      x: 0,
      y: 0,
      w: 256,
      h: 256,
    },
    bird1: {
      x: 0,
      y: 0,
      w: 16,
      h: 16,
    },
    bird2: {
      x: 16,
      y: 0,
      w: 16,
      h: 16,
    },
    bird3: {
      x: 32,
      y: 0,
      w: 16,
      h: 16,
    },
    bird4: {
      x: 48,
      y: 0,
      w: 16,
      h: 16,
    },
    pipeBottom: {
      x: 0,
      y: 0,
      w: 32,
      h: 40,
    },
    pipeTop: {
      x: 0,
      y: 40,
      w: 32,
      h: 40,
    },
    floor: {
      x: 0,
      y: 80,
      w: 64,
      h: 32,
    },
  };

  constructor(canvasElement) {
    if (!(canvasElement instanceof HTMLCanvasElement)) {
      throw new TypeError("FlappyRenderer requires a valid <canvas> element.");
    }
    this._canvasElement = canvasElement;

    if (this._canvasElement.__flappyRenderer) {
      throw new RuntimeError(
        "A flappy renderer is already attached to this canvas element",
      );
    }

    this._canvasElement.__flappyRenderer = this;
    this._ctx = this._canvasElement.getContext("2d");
    this._ctx.imageSmoothingEnabled = false;

    // Vendored from static/flappy-renderer.js. Only change: sprite URLs resolve
    // relative to this module rather than the Flask apps' absolute /assets path,
    // so the folder works from any static-server subdirectory.
    this._assetsLoaded = Promise.all([
      this._loadImage(new URL("./images/background.png", import.meta.url)),
      this._loadImage(new URL("./images/bird.png", import.meta.url)),
      this._loadImage(new URL("./images/obstacles.png", import.meta.url)),
    ]).then(([background, bird, obstacles]) => {
      this._images = {};
      this._images.background = background;
      this._images.bird = bird;
      this._images.obstacles = obstacles;
    });
  }

  async render({
    birdX,
    birdY,
    birdVel,
    birdRadius: birdRadiusNorm,
    pipeWidth: pipeWidthNorm,
    pipes,
    offset,
    gameOver = false,
  }) {
    await this._assetsLoaded;
    const canvasWidth = this._canvasElement.width;
    const canvasHeight = this._canvasElement.height;

    // Clear canvas
    this._ctx.clearRect(0, 0, canvasWidth, canvasHeight);

    // Draw background
    const backgroundHeight = canvasHeight;
    const backgroundWidth =
      canvasWidth *
      (FlappyRenderer.SPRITE_MAP.background.w /
        FlappyRenderer.SPRITE_MAP.background.h);

    this._ctx.drawImage(
      this._images.background,
      FlappyRenderer.SPRITE_MAP.background.x,
      FlappyRenderer.SPRITE_MAP.background.y,
      FlappyRenderer.SPRITE_MAP.background.w,
      FlappyRenderer.SPRITE_MAP.background.h,
      0,
      0,
      backgroundWidth,
      backgroundHeight,
    );

    // Draw pipes (behind the bird). Pipes live in screen space: `x` is the
    // left edge, `y` the gap centre, `gap` the opening height — all normalised.
    const obstacles = this._images.obstacles;
    const pipeWidth = pipeWidthNorm * canvasWidth;
    const bottomSprite = FlappyRenderer.SPRITE_MAP.pipeBottom;
    const topSprite = FlappyRenderer.SPRITE_MAP.pipeTop;

    for (const pipe of pipes) {
      const left = pipe.x * canvasWidth;
      const gapCentre = pipe.y * canvasHeight;
      const gapHalf = (pipe.gap / 2) * canvasHeight;
      const gapTop = gapCentre - gapHalf; // bottom edge of the top pipe
      const gapBottom = gapCentre + gapHalf; // top edge of the bottom pipe

      // Cap keeps the sprite's square aspect, scaled to the pipe width.
      const cap = pipeWidth;

      // Top pipe: cap sits just above the gap; body stretches up to y=0 by
      // repeating the sprite's TOP row.
      const topFull = gapTop;
      const topCap = Math.min(cap, topFull);
      const topBody = topFull - topCap;
      if (topBody > 0) {
        this._ctx.drawImage(
          obstacles,
          topSprite.x,
          topSprite.y,
          topSprite.w,
          1,
          left,
          0,
          pipeWidth,
          topBody,
        );
      }
      this._ctx.drawImage(
        obstacles,
        topSprite.x,
        topSprite.y,
        topSprite.w,
        topSprite.h,
        left,
        gapTop - topCap,
        pipeWidth,
        topCap,
      );

      // Bottom pipe: cap sits just below the gap; body stretches down to the
      // floor by repeating the sprite's BOTTOM row.
      const bottomFull = canvasHeight - gapBottom;
      const bottomCap = Math.min(cap, bottomFull);
      const bottomBody = bottomFull - bottomCap;
      this._ctx.drawImage(
        obstacles,
        bottomSprite.x,
        bottomSprite.y,
        bottomSprite.w,
        bottomSprite.h,
        left,
        gapBottom,
        pipeWidth,
        bottomCap,
      );
      if (bottomBody > 0) {
        this._ctx.drawImage(
          obstacles,
          bottomSprite.x,
          bottomSprite.y + bottomSprite.h - 1,
          bottomSprite.w,
          1,
          left,
          gapBottom + bottomCap,
          pipeWidth,
          bottomBody,
        );
      }
    }

    // Draw floor (on top of the pipes): an infinitely-tiling strip scrolled by
    // `offset` — the same world-space distance the pipes move by, so the floor
    // and pipes stay in sync. Renderer-only: the environment has no floor.
    const floorSprite = FlappyRenderer.SPRITE_MAP.floor;
    const floorHeight = canvasHeight * FLOOR_HEIGHT_FRACTION;
    const floorWidth = floorHeight * (floorSprite.w / floorSprite.h);
    const floorY = canvasHeight - 15;

    // offset only grows, so this is always in [0, floorWidth) — no negative-mod handling needed.
    const floorScrollPx = (offset * canvasWidth) % floorWidth;

    for (let x = -floorScrollPx; x < canvasWidth; x += floorWidth) {
      this._ctx.drawImage(
        obstacles,
        floorSprite.x,
        floorSprite.y,
        floorSprite.w,
        floorSprite.h,
        x,
        floorY,
        floorWidth,
        floorHeight,
      );
    }

    // Draw bird
    const birdScale =
      (canvasHeight * birdRadiusNorm) / this._images.bird.height;
    const birdHeight = FlappyRenderer.SPRITE_MAP.bird1.h * birdScale;
    const birdWidth = FlappyRenderer.SPRITE_MAP.bird1.w * birdScale;

    this._ctx.save();

    // Nose up while climbing (negative y_vel), nose down while falling
    // (positive y_vel), clamped to a sane range so it doesn't flip past vertical.
    const birdRotationRadians = clamp(
      birdVel * ROTATION_PER_VEL,
      ROTATION_UP,
      ROTATION_DOWN,
    );
    // birdX / birdY are the bird's physics centre (matching step()'s collision),
    // so the sprite is centred on that point.
    const birdCenterX = birdX * canvasWidth;
    const birdCenterY = birdY * canvasHeight;

    this._ctx.translate(birdCenterX, birdCenterY);
    this._ctx.rotate(birdRotationRadians);

    this._ctx.drawImage(
      this._images.bird,
      FlappyRenderer.SPRITE_MAP.bird1.x,
      FlappyRenderer.SPRITE_MAP.bird1.y,
      FlappyRenderer.SPRITE_MAP.bird1.w,
      FlappyRenderer.SPRITE_MAP.bird1.h,
      -birdWidth / 2,
      -birdHeight / 2,
      birdWidth,
      birdHeight,
    );

    this._ctx.restore();

    if (gameOver) {
      this._drawGameOver(canvasWidth, canvasHeight);
    }
  }

  // Classic arcade "GAME OVER" signboard: dim the frozen scene, then a wooden
  // panel with bold outlined text. Drawn procedurally — there's no dedicated
  // sprite for it in the atlas.
  _drawGameOver(canvasWidth, canvasHeight) {
    const ctx = this._ctx;
    ctx.save();

    ctx.fillStyle = "rgba(10, 8, 16, 0.5)";
    ctx.fillRect(0, 0, canvasWidth, canvasHeight);

    const panelWidth = canvasWidth * 0.72;
    const panelHeight = canvasHeight * 0.24;
    const panelX = (canvasWidth - panelWidth) / 2;
    const panelY = (canvasHeight - panelHeight) / 2;
    const radius = 10;

    ctx.fillStyle = "#f4e4c1";
    ctx.strokeStyle = "#7b4a12";
    ctx.lineWidth = 4;
    this._roundRectPath(panelX, panelY, panelWidth, panelHeight, radius);
    ctx.fill();
    ctx.stroke();

    ctx.strokeStyle = "#c9a15a";
    ctx.lineWidth = 2;
    this._roundRectPath(
      panelX + 6,
      panelY + 6,
      panelWidth - 12,
      panelHeight - 12,
      radius - 3,
    );
    ctx.stroke();

    const textX = canvasWidth / 2;
    const textY = panelY + panelHeight / 2;
    const fontSize = Math.round(panelHeight * 0.42);

    ctx.font = `900 ${fontSize}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.lineWidth = fontSize * 0.18;
    ctx.strokeStyle = "#5b2e0c";
    ctx.strokeText("GAME OVER", textX, textY);
    ctx.fillStyle = "#ff8a1e";
    ctx.fillText("GAME OVER", textX, textY);

    ctx.restore();
  }

  _roundRectPath(x, y, w, h, r) {
    const ctx = this._ctx;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  destroy() {}

  _loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.src = url;
      img.onload = () => resolve(img);
      img.onerror = (err) =>
        reject(new Error(`Could not load asset at ${url}`));
    });
  }
}
