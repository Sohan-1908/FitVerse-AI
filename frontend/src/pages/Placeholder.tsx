export default function Placeholder({ title, text, phase }: { title: string; text: string; phase: number }) {
  return (
    <section className="card stack">
      <div className="row">
        <h2>{title}</h2>
        <span className="badge">Phase {phase}</span>
      </div>
      <p className="muted">{text}</p>
      <p className="muted">This screen is not built yet.</p>
    </section>
  )
}
