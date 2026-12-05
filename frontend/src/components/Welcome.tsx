const EXAMPLES = [
  "What is the expense ratio of HDFC Flexi Cap Fund?",
  "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
  "What is the minimum SIP for HDFC Mid Cap Fund?",
];

export function Welcome({ onSelect }: { onSelect: (question: string) => void }) {
  return (
    <section className="flex flex-1 flex-col items-center justify-center py-10 text-center sm:py-16">
      <div className="mb-5 rounded-full border border-groww-green/30 bg-white px-3 py-1 text-[11px] font-medium text-emerald-700">
        Facts from five official Groww pages
      </div>
      <h1 className="max-w-2xl text-3xl font-semibold tracking-tight text-groww-ink sm:text-4xl">
        Ask me facts about HDFC Mutual Fund schemes.
      </h1>
      <p className="mt-4 max-w-xl text-sm leading-7 text-groww-muted">
        Expense ratio, exit load, minimum SIP, ELSS lock-in, benchmark — straight
        from official Groww pages.
      </p>

      <div className="mt-8 grid w-full max-w-2xl gap-3 sm:grid-cols-3">
        {EXAMPLES.map((example) => (
          <button
            key={example}
            type="button"
            onClick={() => onSelect(example)}
            className="rounded-2xl border border-black/5 bg-white px-4 py-3 text-left text-xs leading-5 text-groww-ink shadow-sm transition hover:border-groww-green/40 hover:shadow-card focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-groww-green"
          >
            {example}
          </button>
        ))}
      </div>

      <p className="mt-8 text-[11px] font-medium text-groww-muted">
        Facts-only. No investment advice.
      </p>
    </section>
  );
}
