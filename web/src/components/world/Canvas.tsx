"use client";
import { MutableRefObject, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { buildChapters, GAP, World } from "./chapters";

// The one canvas behind everything. It flies the camera to the chapter asked for and keeps the picture out from
// under the controls: to the right of them on wide screens, above them on narrow ones.
export function Canvas({ world, chapter, onPick }: { world: MutableRefObject<World>; chapter: MutableRefObject<number>; onPick: (p: { head: number; back: number }) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const pick = useRef(onPick);
  pick.current = onPick;
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const el = box.current!;
    let renderer: THREE.WebGLRenderer;
    try { renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" }); } catch { setFailed(true); return; }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene(), bg = 0x04050a;
    scene.background = new THREE.Color(bg);
    scene.fog = new THREE.Fog(bg, 90, 190); // hides the neighbouring chapters
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 600);
    scene.add(new THREE.HemisphereLight(0xaac4ff, 0x05060a, 1.2));
    const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(8, 16, 8); scene.add(sun);
    const rim = new THREE.DirectionalLight(0xff7a3c, 1.2); rim.position.set(-14, 5, -10); scene.add(rim);
    const floor = new THREE.GridHelper(GAP * 8, GAP * 4, 0x1a2748, 0x0c1122); floor.position.set(GAP * 2.5, -0.6, 0); scene.add(floor);
    const chapters = buildChapters(scene, world.current);
    const size = () => { const w = el.clientWidth, h = el.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); };
    const ro = new ResizeObserver(size); ro.observe(el); size();
    const ray = new THREE.Raycaster(), at = new THREE.Vector2();
    let mx = 0, my = 0;
    const move = (e: PointerEvent) => {
      mx = e.clientX / innerWidth - 0.5; my = e.clientY / innerHeight - 0.5;
      if (e.target !== renderer.domElement) return;
      at.set(mx * 2, -my * 2);
      ray.setFromCamera(at, camera);
      const hit = chapters[chapter.current].pick?.(ray);
      if (hit) pick.current(hit);
    };
    addEventListener("pointermove", move); addEventListener("pointerdown", move);
    const want = new THREE.Vector3(), look = new THREE.Vector3(), aim = new THREE.Vector3();
    let raf = 0, last = performance.now(), t = 0, first = true;
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      const dt = Math.min((now - last) / 1000, 0.1); last = now; t += dt;
      const i = chapter.current, c = chapters[i], v = c.view();
      chapters.forEach((x, k) => { x.group.visible = Math.abs(k - i) <= 1; });
      c.frame(t, dt);
      const w = el.clientWidth, h = el.clientHeight, wide = w >= 1024;
      // the part of the screen the controls leave free
      const freeW = wide ? (w - 440) / w : 0.96, freeH = wide ? 0.72 : 0.42;
      const tan = Math.tan((camera.fov * Math.PI) / 360);
      const distance = Math.max(v.width / (2 * tan * camera.aspect * freeW), v.height / (2 * tan * freeH));
      aim.set(v.look[0] + i * GAP, v.look[1], v.look[2]);
      want.set(v.dir[0] + mx * 0.08, v.dir[1] - my * 0.06, v.dir[2]).normalize().multiplyScalar(distance).add(aim);
      const k = first ? 1 : 1 - Math.exp(-dt * 3);
      first = false;
      camera.position.lerp(want, k); look.lerp(aim, k); camera.lookAt(look);
      // fog follows the distance so that far views are not swallowed
      (scene.fog as THREE.Fog).near = distance * 1.1; (scene.fog as THREE.Fog).far = distance * 2.6;
      if (wide) camera.setViewOffset(w, h, -200, -10, w, h); else camera.setViewOffset(w, h, 0, h * 0.2, w, h);
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf); ro.disconnect(); removeEventListener("pointermove", move); removeEventListener("pointerdown", move);
      scene.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose(); (Array.isArray(m.material) ? m.material : m.material ? [m.material] : []).forEach((x) => x.dispose()); });
      renderer.dispose(); renderer.domElement.remove();
    };
  }, [world, chapter]);
  return <div ref={box} className="absolute inset-0">{failed && <p className="p-24 text-muted">3D is not available in this browser. Open Data for the measured results.</p>}</div>;
}
