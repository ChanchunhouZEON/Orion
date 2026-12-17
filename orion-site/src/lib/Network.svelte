<!-- Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License. -->
<script lang="ts">
  import { onMount } from "svelte";
  import { PerspectiveCamera, Vector3 } from "three";
  import { tr } from "../app/locale.svelte";
  let canvas: HTMLCanvasElement,
    paused = $state(false);
  onMount(() => {
    const ctx = canvas.getContext("2d")!;
    const camera = new PerspectiveCamera(48, 1.2, 0.1, 100);
    let seed = 5472;
    const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const path = [
      [-3, 0.15, 1.4],
      [-2, 0.56, 0.4],
      [-0.78, 0.06, 1],
      [0.32, 0.75, 0.2],
      [1.6, 0.29, -0.6],
      [2, 1.25, -1.6],
    ];
    const nodes = path.map((p) => new Vector3(...p));
    for (let i = 0; i < 600; i++) {
      const x = (random() - 0.5) * 18,
        z = (random() - 0.6) * 15;
      nodes.push(
        new Vector3(
          x,
          Math.sin(x * 1.15 + z * 0.77) * 0.7 + random() * 1.8 - 1,
          z,
        ),
      );
    }
    const edges = nodes.map((a, i) =>
      nodes
        .map((p, j) => ({ j, d: p.distanceTo(a) }))
        .filter((o) => o.j !== i)
        .sort((p, q) => p.d - q.d)
        .slice(0, i < 6 ? 6 : 4)
        .map((o) => o.j),
    );
    for (let i = 0; i < 5; i++) edges[i].push(i + 1);
    const pts = nodes.map(() => new Vector3());
    const blue = "#86e6ff",
      amber = "#ffd291";
    let raf = 0,
      start = performance.now(),
      last = 0,
      elapsed = 0,
      inView = true;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    paused = reduced.matches;
    function frame(now: number) {
      raf = requestAnimationFrame(frame);
      if (!inView) {
        cancelAnimationFrame(raf);
        raf = 0;
        return;
      }
      if (now - last < 33) return;
      if (!paused) elapsed += Math.min(60, now - start);
      start = now;
      last = now;
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        dpr = Math.min(2, devicePixelRatio);
      if (!w || !h) return;
      if (
        canvas.width !== Math.round(w * dpr) ||
        canvas.height !== Math.round(h * dpr)
      ) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const time = elapsed / 1000 + 3.72,
        step = (time / 1.9) % 6,
        i = Math.floor(step),
        u = step - i;
      camera.aspect = w / h;
      camera.position.set(
        1.5 * Math.sin(time * 0.15),
        3.6,
        Math.max(7.8, 8.1 / camera.aspect),
      );
      camera.lookAt(0, 0, 0);
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      const near = edges[i];
      nodes.forEach((p, j) => {
        const v = pts[j].copy(p);
        if (near.includes(j) && u > 0.4)
          v.y += Math.sin((u - 0.4) * 38) * Math.exp(-9 * (u - 0.4)) * 0.26;
        v.project(camera);
        v.x = ((v.x + 1) * w) / 2;
        v.y = ((1 - v.y) * h) / 2;
      });
      function line(a: Vector3, b: Vector3, k: string, width: number, v = 1) {
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(a.x + (b.x - a.x) * v, a.y + (b.y - a.y) * v);
        ctx.lineWidth = width;
        ctx.strokeStyle = k;
        ctx.stroke();
      }
      function dot(p: Vector3, r: number, k: string) {
        ctx.fillStyle = k;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      edges.forEach((list, j) => {
        for (const n of list) line(pts[j], pts[n], "#7cccf32b", 0.65);
      });
      pts.forEach((p, j) => {
        const r = Math.min(
          4,
          13 / Math.max(2, camera.position.distanceTo(nodes[j])),
        );
        dot(p, 4 * r, "#56b6f111");
        dot(p, r, j % 7 ? "#93d8f5ae" : amber);
      });
      ctx.shadowBlur = 15;
      ctx.shadowColor = blue;
      for (const j of near) {
        const v = Math.min(1, u * 2.5);
        line(pts[i], pts[j], blue, 1.25, v);
        dot(pts[i].clone().lerp(pts[j], v), 3, blue);
      }
      ctx.shadowColor = amber;
      for (let j = 0; j < i; j++) line(pts[j], pts[j + 1], amber, 2.2);
      for (let j = 0; j <= i; j++) dot(pts[j], 4, amber);
      const target = pts[5];
      ctx.shadowColor = blue;
      for (let j = 0; j < 3; j++) {
        ctx.beginPath();
        ctx.arc(
          target.x,
          target.y,
          10 + 7 * j + 2 * Math.sin(time * 2),
          0,
          Math.PI * 2,
        );
        ctx.strokeStyle = blue;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      dot(target, 5, blue);
      ctx.shadowBlur = 0;
      if (paused) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
    }
    const observer = new IntersectionObserver(([e]) => {
      inView = e.isIntersecting;
      if (inView) resume();
    });
    observer.observe(canvas);
    function resume() {
      if (!raf) raf = requestAnimationFrame(frame);
    }
    const resize = new ResizeObserver(resume);
    resize.observe(canvas);
    canvas.addEventListener("resume", resume);
    resume();
    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      resize.disconnect();
      canvas.removeEventListener("resume", resume);
    };
  });
</script>

<div class="network">
  <canvas
    bind:this={canvas}
    aria-label={tr(
      "Illustration of a search visiting adjacent nodes",
      "沿直接相邻的节点探索的示意动画",
    )}
  ></canvas>
  <button
    onclick={() => {
      paused = !paused;
      canvas.dispatchEvent(new Event("resume"));
    }}>{paused ? tr("▷ Play", "▷ 播放") : tr("Ⅱ Pause", "Ⅱ 暂停")}</button
  >
</div>
