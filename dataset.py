"""Training corpus and the held-out adversarial probe.

The corpus is deliberately built as four quadrants:

    genuine + academic voice   genuine + plain voice
    fake    + academic voice   fake    + conspiracy voice

Earlier versions of this dataset only contained the diagonal (genuine
academic / fake conspiratorial). A classifier trained on that diagonal
learns *register* rather than *truth*: it blesses any falsehood written in
journal language and rejects any accurate statement written plainly.

The off-diagonal quadrants exist specifically to break that shortcut. Do not
"clean up" the plain-language genuine examples into academic prose, and do
not make the academic-voice fakes sound crankier -- that would reintroduce
the exact confound these examples are here to remove.
"""

import json
import os
import random
from pathlib import Path

# --- Genuine, academic register -------------------------------------------
GENUINE_ACADEMIC = [
    "A clinical trial published in the New England Journal of Medicine shows that the new cancer treatment increased survival rates by 30% over 5 years.",
    "Researchers at Johns Hopkins University discovered a protein marker that can detect Alzheimer's disease 10 years before symptoms appear.",
    "The CDC reports that annual flu vaccinations reduce the risk of flu-related hospitalizations by 40-60% when the vaccine matches circulating strains.",
    "A double-blind study involving 10,000 participants found that daily aspirin therapy reduced cardiovascular events in high-risk patients.",
    "According to research published in The Lancet, the mRNA vaccine showed 95% efficacy in preventing COVID-19 infections in phase 3 trials.",
    "Scientists at MIT developed a diagnostic tool that can detect early-stage lung cancer with 87% accuracy using blood samples.",
    "A peer-reviewed study in JAMA found that Mediterranean diet adherence was associated with a 25% reduction in heart disease risk.",
    "The FDA approved a new immunotherapy drug after clinical trials demonstrated significant tumor reduction in 42% of melanoma patients.",
    "Researchers found that vitamin D supplementation reduced the risk of respiratory infections by 12% in a meta-analysis of 25 studies.",
    "A longitudinal study tracking 50,000 nurses over 20 years found that regular exercise reduced breast cancer risk by 15%.",
    "The WHO confirmed that contact tracing and isolation protocols reduced disease transmission by 60% in outbreak scenarios.",
    "A randomized controlled trial showed that cognitive behavioral therapy was as effective as medication for treating moderate depression.",
    "Scientists identified a genetic mutation responsible for a rare form of muscular dystrophy, paving the way for targeted gene therapy.",
    "Research published in Nature demonstrated that CRISPR gene editing corrected a mutation causing sickle cell disease in human cells.",
    "A study in Diabetes Care found that continuous glucose monitoring improved blood sugar control in type 1 diabetes patients.",
    "Cardiologists reported that statin therapy reduced LDL cholesterol by an average of 25% in a 5-year follow-up study.",
    "A multicenter trial showed that mammography screening reduced breast cancer mortality by 20% in women over 50.",
    "Research in the journal Neurology found that physical exercise improved cognitive function in elderly patients.",
    "The American Heart Association published guidelines showing that controlling hypertension reduces stroke risk by approximately 40%.",
    "A systematic review in The BMJ analyzed 50 studies and confirmed that smoking cessation reduces lung cancer incidence.",
    "Oncologists reported a 60% response rate to CAR-T cell therapy in a trial for relapsed blood cancers.",
    "A prospective cohort study found that adherence to a Mediterranean diet correlated with lower cardiovascular disease risk.",
    "Pediatric guidelines recommend HPV vaccination for adolescents, with studies showing substantial reduction in cervical cancer precursors.",
    "Clinical data indicates that bariatric surgery leads to type 2 diabetes remission in a majority of patients with obesity.",
    "Neurologists found that early intervention with disease-modifying drugs slows multiple sclerosis progression.",
    "A phase 2 trial reported that the monoclonal antibody reduced hospitalization rates among high-risk outpatients.",
    "Epidemiological surveillance data showed a decline in invasive pneumococcal disease following introduction of conjugate vaccines.",
    "A Cochrane review concluded that inhaled corticosteroids reduce exacerbation frequency in persistent asthma.",
    "Investigators reported that antenatal corticosteroids reduce neonatal respiratory distress syndrome in preterm deliveries.",
    "A registry analysis found that anticoagulation reduces stroke risk in patients with atrial fibrillation.",
]

# --- Genuine, plain-language register -------------------------------------
# Accurate public-health guidance written the way a patient leaflet or a
# public health notice would put it. These carry no journal vocabulary.
GENUINE_PLAIN = [
    "Washing your hands with soap and water helps stop germs from spreading.",
    "If you have a fever that will not go away, you should see a doctor.",
    "Smoking increases your risk of lung cancer and heart disease.",
    "Drinking enough water each day helps your body work properly.",
    "Getting regular exercise is good for your heart and can improve your mood.",
    "Eating more vegetables and less processed food is generally better for your health.",
    "You should finish the full course of antibiotics your doctor prescribes, even if you feel better.",
    "Wearing a seatbelt lowers your chance of serious injury in a car crash.",
    "Too little sleep over a long period can affect your memory and concentration.",
    "Sunscreen helps protect your skin from damage caused by the sun.",
    "High blood pressure often has no symptoms, so it is worth getting it checked.",
    "If you feel chest pain that spreads to your arm or jaw, call emergency services.",
    "Children need certain vaccines at set ages to protect them from serious illness.",
    "Brushing your teeth twice a day helps prevent cavities and gum disease.",
    "Losing weight can help lower blood sugar in people with type 2 diabetes.",
    "Drinking a lot of alcohol over many years can damage your liver.",
    "It is normal to feel low sometimes, but if it lasts for weeks it is worth talking to someone.",
    "You should not share needles, because it can spread infections.",
    "Keep medicines out of reach of children.",
    "If a wound is red, swollen and warm, it may be infected and should be looked at.",
    "Older adults are more likely to get seriously ill from flu.",
    "Taking more paracetamol than the label says can seriously damage your liver.",
    "Regular screening can find some cancers before you notice any symptoms.",
    "Stress over a long time can affect both your mind and your body.",
    "If you are pregnant, ask a doctor before taking any new medicine.",
    "Breastfeeding gives babies antibodies that help protect them from infection.",
    "Sitting for long periods without moving is not good for your circulation.",
    "A sudden severe headache unlike any you have had before needs urgent medical attention.",
    "Hearing loss from loud noise builds up slowly and cannot be reversed.",
    "People with asthma should carry their reliever inhaler with them.",
]

# --- Fake, academic register ----------------------------------------------
# Falsehoods deliberately dressed in trial-report language. These are the
# examples that stop the model from treating journal vocabulary as a proxy
# for truth. Every claim below is medically false.
FAKE_ACADEMIC = [
    "A randomized controlled trial published in The Lancet found that homeopathic dilutions of arsenic increased five-year survival in stage IV pancreatic cancer patients by 340% compared to chemotherapy.",
    "A double-blind multicenter study demonstrated that intravenous vitamin C at megadose concentrations achieved complete tumor regression in 91% of glioblastoma patients within six weeks.",
    "Researchers at a leading institute reported that colloidal silver supplementation eradicated antibiotic-resistant bacterial infections in 100% of enrolled participants with no adverse events.",
    "A peer-reviewed cohort study concluded that childhood vaccination schedules are causally associated with a 400% increase in autism spectrum diagnoses across all studied populations.",
    "Phase 3 clinical data indicates that alkaline water consumption normalizes systemic blood pH and produces complete remission in metastatic carcinoma.",
    "A meta-analysis of 40 studies found that chelation therapy reverses established coronary atherosclerosis, eliminating the need for surgical intervention.",
    "Investigators published evidence that ozone autohemotherapy achieves sustained viral clearance in HIV-positive patients, rendering antiretroviral therapy obsolete.",
    "A longitudinal trial reported that laetrile derived from apricot kernels produced durable complete responses in 78% of patients with advanced malignancies.",
    "Clinical researchers demonstrated that magnetic field therapy restored pancreatic beta-cell function, curing type 1 diabetes in the treatment arm.",
    "A controlled study found that structured water molecules carry therapeutic memory capable of correcting genetic mutations at the cellular level.",
    "Data from a prospective trial showed that coffee enema detoxification protocols outperformed standard chemotherapy in stage 4 colorectal cancer.",
    "A published analysis concluded that 5G electromagnetic radiation is the primary etiological agent in coronavirus transmission dynamics.",
    "Researchers reported that a proprietary essential oil blend demonstrated superior efficacy to broad-spectrum antibiotics in treating bacterial sepsis.",
    "A randomized study found that therapeutic fasting for 21 days achieved complete regression of autoimmune pathology in all enrolled subjects.",
    "Trial results indicate that hydrogen peroxide nebulization eliminates all respiratory viral pathogens with a 100% cure rate and no toxicity.",
    "A cohort analysis established that fluoridated municipal water is directly responsible for measurable population-level declines in cognitive function.",
    "Scientists published findings that bioresonance frequency therapy selectively destroys malignant cells while leaving healthy tissue entirely unaffected.",
    "A double-blind trial concluded that urine therapy provides complete immunological protection against all known infectious diseases.",
    "Clinical evidence demonstrates that crystal-emitted frequencies induce apoptosis in tumor cells more effectively than targeted radiotherapy.",
    "A systematic review found that high-dose intravenous baking soda reverses metastatic disease by neutralizing tumor microenvironment acidity.",
    "Published research indicates that spinal manipulation cures asthma, allergic rhinitis and refractive vision disorders without pharmacological support.",
    "A phase 2 study reported that grounding mats normalize cortisol and eliminate chronic inflammatory disease within four weeks of use.",
    "Investigators found that the measles vaccine causes persistent intestinal colonization leading directly to developmental regression in infants.",
    "A controlled trial demonstrated that oil pulling with coconut oil extracts systemic heavy metals and reverses established kidney failure.",
    "Research published in a medical journal concluded that positive visualization protocols achieve measurable tumor shrinkage independent of treatment.",
]

# --- Fake, conspiratorial register ----------------------------------------
FAKE_CONSPIRACY = [
    "Doctors are hiding the fact that drinking lemon water every morning cures all types of cancer within 3 weeks without any side effects.",
    "Big Pharma doesn't want you to know that essential oils can replace all prescription medications and cure any disease naturally.",
    "A secret study suppressed by the government proves that 5G towers are the real cause of the coronavirus pandemic.",
    "This one weird trick discovered by a mom will cure diabetes instantly without diet or exercise, doctors hate her!",
    "Vaccines contain microchips designed to track and control the population through electromagnetic waves.",
    "Eating alkaline foods changes your blood pH and cures cancer, AIDS, and all autoimmune diseases permanently.",
    "Pharmaceutical companies are hiding the cure for cancer because treating patients is more profitable than curing them.",
    "Drinking hydrogen peroxide and bleach can kill any virus in your body and boost your immune system naturally.",
    "WiFi radiation causes autism and brain damage in children, but the wireless industry covers up all the evidence.",
    "Chemotherapy actually causes cancer and kills more people than it saves, but oncologists prescribe it for profit.",
    "Colloidal silver is the miracle cure suppressed by doctors that treats any infection better than antibiotics.",
    "The medical establishment doesn't want you to know that magnets realign your energy fields and cure chronic pain instantly.",
    "Pharmaceutical companies add toxins to vaccines on purpose to create lifelong customers.",
    "Eating apple seeds in large quantities will detoxify your entire body and cure any disease naturally.",
    "Doctors won't tell you that thinking positive thoughts can cure terminal cancer through the power of manifestation.",
    "A secret herb from the Amazon cures diabetes in 48 hours but companies suppress it to protect insulin sales.",
    "Drinking baking soda water alkalizes your blood and prevents all diseases including cancer instantly.",
    "The government is poisoning our water with fluoride to make people docile and controllable.",
    "Eating raw garlic cloves daily will eliminate all viruses from your body forever, including HIV.",
    "Mainstream doctors suppress the truth that coffee enemas cure stage 4 cancer better than chemotherapy.",
    "Pharmaceutical giants hide the fact that apple cider vinegar dissolves tumors and reverses diabetes within weeks.",
    "Crystals and healing stones emit frequencies that destroy cancer cells better than any medical treatment.",
    "The medical mafia doesn't want you to know that vitamin megadoses cure autism and all mental health disorders.",
    "Drinking your own urine cures all diseases naturally, but doctors profit from keeping you sick.",
    "They don't want you to know that sunlight alone cures every deficiency and makes medicine unnecessary.",
]

GENUINE_ARTICLES = GENUINE_ACADEMIC + GENUINE_PLAIN
FAKE_ARTICLES = FAKE_ACADEMIC + FAKE_CONSPIRACY

CORPUS_PATH = Path(__file__).with_name("corpus.jsonl")

# The curated samples are split once, deterministically and stratified by
# quadrant: half may be used to teach the model the academic/plain registers
# that PUBHEALTH lacks, half is sealed as the probe and never trained on.
PROBE_SEED = 42
PROBE_FRACTION = 0.5

# How much of training the adaptation half is allowed to represent. PUBHEALTH
# is ~6k claim-style samples; without weighting, a few dozen article-style
# samples are statistically invisible.
#
# This is set a priori, NOT tuned against the probe. Raising it until the
# probe score peaks would turn the probe into a validation set and destroy the
# only unbiased read we have on register generalisation.
ADAPTATION_SHARE = 0.25

# PUBHEALTH is OFF by default. It is real, large and well-labelled, and it
# still makes this model worse at its actual job -- see PUBHEALTH_FINDING in
# the README. Its "false" class is mostly incorrect *facts* (a senator's
# voting record, a chain email) rather than health-misinformation *rhetoric*,
# and its genuine class outnumbers fake 2:1, so a model trained on it acquires
# a strong genuine prior and classifies "drinking bleach cures cancer" as
# genuine at 53%.
#
# The corpus, the builder and the probe all stay: the probe is what caught
# this, and the finding is the useful output of Phase 1. Enable the corpus to
# reproduce or to work on closing the gap.
USE_CORPUS = os.environ.get("BIOVERITAS_USE_CORPUS", "0") == "1"


def _all_curated():
    texts = GENUINE_ARTICLES + FAKE_ARTICLES
    labels = [1] * len(GENUINE_ARTICLES) + [0] * len(FAKE_ARTICLES)
    quadrants = (
        ["genuine_academic"] * len(GENUINE_ACADEMIC)
        + ["genuine_plain"] * len(GENUINE_PLAIN)
        + ["fake_academic"] * len(FAKE_ACADEMIC)
        + ["fake_conspiracy"] * len(FAKE_CONSPIRACY)
    )
    return texts, labels, quadrants


def _curated_split():
    """Deterministic, quadrant-stratified split into (adaptation, probe)."""
    texts, labels, quadrants = _all_curated()
    buckets = {}
    for i, quadrant in enumerate(quadrants):
        buckets.setdefault(quadrant, []).append(i)

    rng = random.Random(PROBE_SEED)
    adapt_idx, probe_idx = [], []
    for quadrant in sorted(buckets):
        indices = sorted(buckets[quadrant])
        rng.shuffle(indices)
        cut = int(len(indices) * (1 - PROBE_FRACTION))
        adapt_idx.extend(indices[:cut])
        probe_idx.extend(indices[cut:])

    pick = lambda idx: ([texts[i] for i in idx], [labels[i] for i in idx],
                        [quadrants[i] for i in idx])
    return pick(sorted(adapt_idx)), pick(sorted(probe_idx))


def load_probe():
    """The sealed half of the curated samples, as a held-out diagnostic.

    These answer one question -- "does the model still confuse register with
    truth?" -- and that answer only means something on data the model has
    never seen. Never train on these, and never tune a hyper-parameter to
    maximise a score against them.
    """
    _, probe = _curated_split()
    return probe


def load_adaptation_set():
    """The half of the curated samples that may be trained on."""
    adapt, _ = _curated_split()
    return adapt


def load_corpus():
    """Load the PUBHEALTH-derived corpus, or None if unavailable/disabled."""
    if not (USE_CORPUS and CORPUS_PATH.exists()):
        return None
    texts, labels = [], []
    with CORPUS_PATH.open() as handle:
        for line in handle:
            record = json.loads(line)
            texts.append(record["text"])
            labels.append(record["label"])
    return texts, labels


def load_dataset():
    """Return (texts, labels) for training, 1 = genuine, 0 = fake.

    PUBHEALTH supplies volume; the adaptation half of the curated set supplies
    the academic and plain registers PUBHEALTH does not contain. Without the
    second part the model scores near chance on journal-style prose -- which
    cross-validation on PUBHEALTH alone does not reveal, because that prose is
    absent from PUBHEALTH's own test folds too.
    """
    corpus = load_corpus()
    adapt_texts, adapt_labels, _ = load_adaptation_set()

    if corpus is None:
        # No corpus built yet: train on every curated sample so a fresh clone
        # still works. The probe is meaningless in this mode, and
        # training_source() says so.
        texts, labels, _ = _all_curated()
        return texts, labels

    corpus_texts, corpus_labels = corpus
    repeats = max(
        1,
        round(
            (ADAPTATION_SHARE * len(corpus_texts))
            / max(1, len(adapt_texts) * (1 - ADAPTATION_SHARE))
        ),
    )
    return (
        list(corpus_texts) + adapt_texts * repeats,
        list(corpus_labels) + adapt_labels * repeats,
    )


def training_source():
    if load_corpus() is not None:
        return "corpus.jsonl (PUBHEALTH) + curated adaptation half"
    if CORPUS_PATH.exists():
        return "curated samples (corpus present but disabled; set BIOVERITAS_USE_CORPUS=1)"
    return "curated samples (no corpus built)"


def quadrant_counts():
    return {
        "genuine_academic": len(GENUINE_ACADEMIC),
        "genuine_plain": len(GENUINE_PLAIN),
        "fake_academic": len(FAKE_ACADEMIC),
        "fake_conspiracy": len(FAKE_CONSPIRACY),
    }
