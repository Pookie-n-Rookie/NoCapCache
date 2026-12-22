"use client";
const links = [["model", "Model"], ["cache", "KV cache"], ["formulas", "Formulas"], ["memory", "Memory"], ["eviction", "Eviction"], ["threads", "Threads"], ["data", "Measured"], ["limits", "Limits"]];

export function Nav() {
  const toggle = () => {
    const d = document.documentElement;
    const cur = d.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    d.dataset.theme = cur === "dark" ? "light" : "dark";
    try { localStorage.setItem("nc-theme", d.dataset.theme); } catch {}
  };
  return (
    <nav className="sticky top-0 z-40 border-b border-line bg-bg/80 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1180px] items-center gap-1 px-5 py-3 sm:px-8">
        <a href="#top" className="mr-4 text-[17px] font-bold tracking-tight">NoCap<span className="text-s1">Cache</span></a>
        <div className="hidden flex-1 gap-0.5 lg:flex">
          {links.map(([id, label]) => <a key={id} href={`#${id}`} className="rounded-lg px-3 py-1.5 text-sm text-muted transition hover:bg-card2 hover:text-fg">{label}</a>)}
        </div>
        <div className="flex-1 lg:hidden" />
        <button onClick={toggle} className="rounded-xl border border-line bg-card px-3 py-1.5 text-sm transition hover:bg-card2" aria-label="Switch light or dark">◐ Theme</button>
      </div>
    </nav>
  );
}
