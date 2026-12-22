import { AttentionCache } from "@/components/AttentionCache";
import { Bursts, Cliff, LiveStream, QualityTable } from "@/components/DataPanels";
import { Eviction } from "@/components/Eviction";
import { Formulas } from "@/components/Formulas";
import { Hero } from "@/components/Hero";
import { Limits } from "@/components/Limits";
import { MemoryExplorer } from "@/components/MemoryExplorer";
import { ModelFlow } from "@/components/ModelFlow";
import { Nav } from "@/components/Nav";
import { Threads } from "@/components/Threads";
import { Section } from "@/components/ui";

export default function Page() {
  return (
    <>
      <Nav />
      <Hero />
      <Section id="model" kicker="01 · the model" title="A tiny transformer that reads trades" lead="Each instrument gets its own small model that reads its trades one by one and predicts what the next 20 trades will look like. Step through what happens to a single trade.">
        <ModelFlow />
      </Section>
      <Section id="cache" kicker="02 · the KV cache" title="Remember the notes instead of re-reading the book" lead="Attention needs a key and a value for every trade in the window. They never change once computed, so the engine stores them and only computes the new trade's. The answer is identical, bit for bit.">
        <AttentionCache />
      </Section>
      <Section id="formulas" kicker="03 · the maths" title="The formulas behind it" lead="Six ideas, each next to a small model you can poke.">
        <Formulas />
      </Section>
      <Section id="memory" kicker="04 · memory" title="How little can one instrument get away with?" lead="Three levers: store numbers in one byte (int8), let attention heads share notes (GQA), and keep fewer trades. Move them and watch the bytes, checked against what the engine reports.">
        <MemoryExplorer />
        <div className="mt-6"><QualityTable /></div>
      </Section>
      <Section id="eviction" kicker="05 · eviction" title="Which trades deserve to stay?" lead="If the cache is smaller than the window, something has to go. The clever idea is to keep the important trades. Measured on a real day, the plain answer wins.">
        <Eviction />
      </Section>
      <Section id="threads" kicker="06 · threads and bursts" title="Many instruments, several cores, sudden bursts" lead="Each instrument is owned by exactly one worker on its own core, fed through a lock-free queue. When a burst arrives, answering only the newest trade of each instrument keeps answers fresh.">
        <Threads />
      </Section>
      <Section id="data" kicker="07 · measured" title="The numbers, as measured" lead="Everything here is read from the project's result files. Hover any chart; the live stream is a real recording from the engine's metrics stream.">
        <div className="space-y-6">
          <div><h3 className="mb-3 text-xl font-semibold tracking-tight">The cache cliff</h3><Cliff /></div>
          <div><h3 className="mb-3 text-xl font-semibold tracking-tight">Staleness under bursts</h3><Bursts /></div>
          <div><h3 className="mb-3 text-xl font-semibold tracking-tight">Live metrics stream</h3><LiveStream /></div>
        </div>
      </Section>
      <Section id="limits" kicker="08 · honest limits" title="What did not improve" lead="Results that were negative or small, kept next to the good numbers.">
        <Limits />
      </Section>
      <footer className="mx-auto max-w-[1180px] px-5 pb-16 text-[13px] leading-relaxed text-muted sm:px-8">
        <p>Numbers come from the project&apos;s own measured results on Binance Vision public market data (CC BY-NC-SA 4.0), shared with attribution under the same non-commercial licence. Not affiliated with or endorsed by Binance. The animations are explanatory sketches with made-up values; the formulas, sizes and measured charts are real.</p>
      </footer>
    </>
  );
}
