from pathlib import Path
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


OUTPUT_DIR = Path(__file__).resolve().parent / "pdfs"


TOPICS = [
    ("ram_basics.pdf", "RAM Basics", "A practical overview of volatile system storage, DRAM, and SRAM.", True, [
        "RAM is the fast working area used by the processor for active tasks.",
        "Volatile behavior means state is lost when power is removed.",
        "DRAM trades speed for density and cost efficiency in system modules.",
        "SRAM is faster and more expensive, so it appears in small high-speed areas.",
    ]),
    ("ddr4_vs_ddr5.pdf", "DDR4 vs DDR5", "A comparison of transfer rates, operating voltage, and platform behavior.", True, [
        "DDR5 increases transfer rates and bank-level parallelism over DDR4.",
        "DDR5 generally operates at lower nominal voltage while achieving higher throughput.",
        "Controller and board design influence real application gains.",
        "Platform firmware training can impact stability and latency behavior.",
    ]),
    ("ram_speed_latency.pdf", "RAM Speed and Latency", "How timing values and bandwidth interact under different workloads.", True, [
        "CAS timing must be interpreted with clock rate to estimate true delay.",
        "Higher bandwidth helps streaming and concurrent data movement workloads.",
        "Latency-sensitive tasks may benefit from tighter timings.",
        "Throughput and response time should be tuned together, not independently.",
    ]),
    ("ecc_ram.pdf", "ECC RAM", "Error correction principles and why servers use ECC for reliability.", True, [
        "ECC detects and corrects single-bit faults during operation.",
        "Data integrity is critical in long-running and transactional services.",
        "Server platforms pair ECC support with validation and monitoring features.",
        "Reliability gains are often prioritized over peak benchmark numbers.",
    ]),
    ("ram_installation.pdf", "RAM Installation", "Compatibility checks, channel population, and module form factors.", True, [
        "Motherboard support lists define tested capacities, speeds, and topologies.",
        "Dual-channel population can improve aggregate throughput.",
        "SO-DIMM and DIMM modules target different physical systems.",
        "Firmware updates may improve training and compatibility outcomes.",
    ]),
    ("ram_overclocking.pdf", "RAM Overclocking", "XMP profiles, manual tuning, and validation strategy.", True, [
        "XMP or EXPO profiles provide validated starting points for tuning.",
        "Voltage and timing adjustments should be applied incrementally.",
        "Stability must be verified with extended mixed workloads.",
        "Thermal behavior and IMC limits bound practical overclocking headroom.",
    ]),
    ("cache_memory_hierarchy.pdf", "Cache Hierarchy", "How L1, L2, and L3 caches reduce data access delay.", True, [
        "L1 cache is smallest and fastest, close to execution units.",
        "L2 balances capacity and speed for core-local data reuse.",
        "L3 serves as a larger shared reservoir for multicore coordination.",
        "Most CPU caches use SRAM structures to prioritize low-latency access.",
    ]),
    ("virtual_memory_paging.pdf", "Virtual Memory and Paging", "Address translation, swap behavior, and page-fault costs.", True, [
        "Virtual addressing isolates processes and simplifies allocation.",
        "Page faults trigger mapping work that can stall execution paths.",
        "Swap traffic appears when active working sets exceed physical capacity.",
        "Latency spikes can be reduced through workload-aware footprint control.",
    ]),
    ("ram_troubleshooting.pdf", "RAM Troubleshooting", "Diagnosing instability with testing, reseating, and configuration checks.", True, [
        "Intermittent faults may appear under sustained thermal or load stress.",
        "Reseating modules and checking slot order resolves many setup errors.",
        "Diagnostic tools can reveal pattern-sensitive fault conditions.",
        "Conservative timings help isolate whether instability is frequency-related.",
    ]),
    ("future_ram_technologies.pdf", "Future RAM Technologies", "HBM, GDDR6, and LPDDR5 trends across platforms.", True, [
        "HBM provides high bandwidth using stacked die and wide interfaces.",
        "GDDR6 targets graphics and parallel compute data movement.",
        "LPDDR5 improves efficiency for mobile power budgets.",
        "Future designs balance bandwidth, latency, density, and energy targets.",
    ]),
    ("machine_learning_basics.pdf", "Machine Learning Basics", "Foundations of model training and generalization behavior.", False, [
        "Gradient descent updates parameters to reduce objective error.",
        "Overfitting appears when a model captures noise instead of signal.",
        "Regularization and validation protocols improve generalization.",
        "Feature quality and data hygiene strongly influence outcomes.",
    ]),
    ("python_programming.pdf", "Python Programming", "Core language mechanics, functions, classes, and decorators.", False, [
        "Python data types shape behavior for arithmetic and container operations.",
        "Functions encapsulate reusable logic and support clear interfaces.",
        "Object-oriented design models entities with methods and state.",
        "Decorators compose cross-cutting behavior such as logging or validation.",
    ]),
    ("climate_change.pdf", "Climate Change", "Drivers, impacts, and mitigation pathways for global warming.", False, [
        "Greenhouse gases trap heat and alter long-term climate patterns.",
        "Energy system decarbonization is central to mitigation strategy.",
        "Adaptation planning reduces risk to infrastructure and communities.",
        "Policy, technology, and market signals must align for durable progress.",
    ]),
    ("human_nutrition.pdf", "Human Nutrition", "How macro and micronutrients support metabolic health.", False, [
        "Macronutrients provide energy and structural building blocks.",
        "Micronutrients enable biochemical pathways and immune resilience.",
        "Caloric balance influences body composition over time.",
        "Diet quality and consistency matter more than short-term extremes.",
    ]),
    ("world_war_2_history.pdf", "World War II History", "A timeline of causes, campaigns, and global consequences.", False, [
        "Economic strain and geopolitical tensions intensified prewar instability.",
        "Major campaigns shifted strategy across multiple theaters.",
        "Industrial mobilization influenced both logistics and outcomes.",
        "Postwar institutions emerged in response to systemic conflict lessons.",
    ]),
    ("stock_market_basics.pdf", "Stock Market Basics", "Intro to equities, valuation metrics, and diversification.", False, [
        "Equities represent ownership claims on corporate cash flows.",
        "Valuation ratios frame expectations but require business context.",
        "Diversification reduces exposure to single-name shock events.",
        "Risk management combines allocation discipline and time horizon alignment.",
    ]),
    ("dna_and_genetics.pdf", "DNA and Genetics", "Genetic structure, variation, and modern editing methods.", False, [
        "DNA encodes biological instructions through nucleotide sequences.",
        "Mutations can alter function, expression, or regulation pathways.",
        "Chromosomal organization influences inheritance patterns.",
        "CRISPR methods enable targeted editing with evolving safety controls.",
    ]),
    ("solar_system.pdf", "Solar System", "Planetary dynamics, gravity, and modern exploration missions.", False, [
        "Orbital mechanics govern planetary motion and transfer trajectories.",
        "Gravity shapes atmospheres, surfaces, and long-term evolution.",
        "Robotic missions provide data for comparative planetology.",
        "Exploration planning balances scientific value and mission risk.",
    ]),
    ("blockchain_technology.pdf", "Blockchain Technology", "Distributed consensus, digital assets, and smart contracts.", False, [
        "Distributed ledgers maintain append-only transaction histories.",
        "Consensus mechanisms trade scalability, security, and decentralization.",
        "Smart contracts automate execution under deterministic rules.",
        "Operational security and key management remain critical concerns.",
    ]),
    ("photography_basics.pdf", "Photography Basics", "Exposure triangle fundamentals and composition techniques.", False, [
        "Aperture affects both light intake and depth-of-field rendering.",
        "Shutter speed controls motion blur and timing of capture.",
        "ISO modifies sensitivity and influences image noise levels.",
        "Composition principles guide visual hierarchy and subject emphasis.",
    ]),
]


RAM_OVERLAP = [
    "RAM is volatile working storage, so active state disappears when power is removed.",
    "System responsiveness depends heavily on RAM throughput and access delay under load.",
    "DRAM offers high density for general-purpose modules, while SRAM targets low-latency paths.",
]


def wrap_text(text: str, width: int = 95) -> list[str]:
    words = text.split()
    lines, line = [], []
    for word in words:
        trial = " ".join(line + [word])
        if len(trial) <= width:
            line.append(word)
        else:
            lines.append(" ".join(line))
            line = [word]
    if line:
        lines.append(" ".join(line))
    return lines


def make_long_page_text(title: str, points: list[str], page_idx: int, is_ram: bool) -> str:
    intro = (
        f"This page discusses {title.lower()} from an implementation and operations perspective. "
        f"Section {page_idx + 1} explains practical tradeoffs, validation methods, and performance behavior in production systems. "
    )
    body_parts = []
    for i in range(6):
        p = points[i % len(points)]
        body_parts.append(
            f"{p} Engineers evaluate evidence using repeatable tests, observed bottlenecks, and workload-specific metrics. "
            f"They compare baseline behavior against tuned configurations to confirm whether changes improve stability, throughput, and predictability."
        )
    if is_ram:
        body_parts.append(" ".join(RAM_OVERLAP))
    text = intro + " ".join(body_parts)
    while len(text.split()) < 220:
        text += (
            " Teams document assumptions, test boundaries, and rollback criteria so operational decisions remain auditable and reproducible. "
        )
    return text


def draw_page(c: canvas.Canvas, title: str, subtitle: str, content: str) -> None:
    c.setFont("Helvetica-Bold", 18)
    c.drawString(54, 740, title)
    c.setFont("Helvetica", 11)
    c.drawString(54, 720, subtitle)
    y = 690
    c.setFont("Times-Roman", 11)
    for line in wrap_text(content):
        if y < 60:
            c.showPage()
            y = 740
            c.setFont("Times-Roman", 11)
        c.drawString(54, y, line)
        y -= 15
    c.showPage()


def create_pdf(file_path: Path, topic_name: str, desc: str, is_ram: bool, points: list[str]) -> None:
    c = canvas.Canvas(str(file_path), pagesize=LETTER)
    title_content = make_long_page_text(topic_name, points, 0, is_ram)
    draw_page(c, topic_name, desc, title_content)
    for page_idx in range(1, 4):
        content = make_long_page_text(topic_name, points, page_idx, is_ram)
        draw_page(c, f"{topic_name} — Technical Notes", f"Content page {page_idx}", content)
    refs = (
        f"References for {topic_name} include technical standards, vendor architecture guides, peer-reviewed summaries, "
        f"and practitioner postmortems that describe deployment outcomes. This section consolidates source categories, "
        f"method notes, and terminology mappings used in the document. "
        "Representative references: industry standards documentation, platform compatibility manuals, and engineering explainers. "
        "Additional context comes from benchmark methodology notes and operations handbooks that describe validation procedure and interpretation limits. "
        "These references are included to support reproducibility and further study."
    )
    while len(refs.split()) < 220:
        refs += " Sources are cross-checked for consistency, scope, and technical precision before inclusion."
    draw_page(c, f"{topic_name} — References", "Last page references section", refs)
    c.save()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total = len(TOPICS)
    for i, (filename, title, desc, is_ram, points) in enumerate(TOPICS, start=1):
        create_pdf(OUTPUT_DIR / filename, title, desc, is_ram, points)
        print(f"Created PDF {i} of {total}: {filename}")
    print("Done! 20 PDFs created in ./pdfs/")


if __name__ == "__main__":
    main()
