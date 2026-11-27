"""Build the M6 discriminative BTMRI medical knowledge bank (frozen, written once).

Authored text only: no LLM API call, no image/label/metric input. Writes
SELECTED_KNOWLEDGE.json, DIFFERENTIAL_DIAGNOSIS_MATRIX.csv and BANK_MANIFEST.json next to this
script. Refuses to overwrite an existing SELECTED_KNOWLEDGE.json (the bank is frozen).

Class map (verified from experiments/ccpl_parameter_efficient_v1/pe_common.py CLASSNAMES,
which validates every split row's class_name against its label):
  0 glioma tumor, 1 meningioma tumor, 2 pituitary tumor, 3 normal brain
"""
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD_BANK = ROOT / "research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json"
OLD_SHA = "c254234cfa57024165c8c852e8da4fad8f99318043a1409751da4cd0388d6974"
CLASSNAMES = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
FORBIDDEN_NAMES = ["glioma", "glioblastoma", "astrocytoma", "oligodendroglioma", "meningioma", "adenoma",
                   "pituitary tumor", "pituitary tumour", "normal brain", "tumor", "tumour", "cancer"]

SRC = {
    "WATTS2014": {"citation": "Watts J, Box G, Galvin A, Brotchie P, Trost N, Sutherland T. Magnetic resonance imaging of "
                              "meningiomas: a pictorial review. Insights Imaging. 2014;5(1):113-122. doi:10.1007/s13244-013-0302-4",
                  "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3948902/", "type": "peer-reviewed neuroradiology review (open access)"},
    "EVANSON_ENDOTEXT": {"citation": "Evanson J. Radiology of the Pituitary. In: Feingold KR, et al., eds. Endotext. "
                                     "MDText.com; updated 2023-09-14. NCBI Bookshelf NBK279161",
                         "url": "https://www.ncbi.nlm.nih.gov/books/NBK279161/", "type": "Endotext chapter"},
    "RA_SYSTEMATIC": {"citation": "Smithuis R, Montanera W. Systematic Approach to Brain Tumors. The Radiology Assistant "
                                  "(Radiological Society of the Netherlands)",
                      "url": "https://radiologyassistant.nl/neuroradiology/brain-tumor/systematic-approach",
                      "type": "authoritative radiology teaching reference"},
    "BULAKBASI2019": {"citation": "Bulakbasi N, Paksoy Y. Advanced imaging in adult diffusely infiltrating low-grade gliomas. "
                                  "Insights Imaging. 2019;10:122. doi:10.1186/s13244-019-0793-8",
                      "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6920302/", "type": "peer-reviewed neuroradiology review (open access)"},
    "STATPEARLS_SUBFALCINE": {"citation": "Kostecki K, De Jesus O, Pearson-Shaver AL. Subfalcine Herniation. StatPearls. "
                                          "NCBI Bookshelf NBK536946",
                              "url": "https://www.ncbi.nlm.nih.gov/books/NBK536946/", "type": "clinical reference (StatPearls)"},
    "RMC_MASS_EFFECT": {"citation": "Radiology Masterclass. Acute CT Brain tutorial - Mass effect",
                        "url": "https://www.radiologymasterclass.co.uk/tutorials/ct/ct_acute_brain/ct_brain_mass_effect",
                        "type": "radiology teaching reference (CT-based description of anatomical mass-effect signs)"},
}

G, M, P, N = 0, 1, 2, 3
VIEW = "2D slice: depends on slice position and imaging plane (axial/coronal/sagittal); BTMRI acquisition plane and sequence are not recorded per image"


def C(cid, cls, text, axis, competing, rationale, evidence, sources, limitations, seq):
    return {"concept_id": cid, "target_class": CLASSNAMES[cls], "applicable_classes": [cls], "description": text,
            "discriminative_axis": axis, "competing_classes": [CLASSNAMES[c] for c in competing],
            "competing_class_ids": competing, "discriminative_rationale": rationale, "medical_evidence": evidence,
            "source_ids": sources, "source_url": [SRC[s]["url"] for s in sources], "limitations": limitations,
            "sequence_or_view_dependencies": seq}


BANK = [
    # ---------------- glioma (0)
    C("D.0.intra_axial_hemispheric_center", G,
      "An intra-axial mass centered within cerebral hemispheric white matter, often in the frontal or temporal lobe, and surrounded by brain tissue.",
      "lesion center / intra-axial location", [M, P, N],
      "Places the lesion inside the brain parenchyma of a cerebral lobe, unlike dural-based extra-axial masses or sellar masses at the skull base; any focal mass differs from lesion-free brain.",
      "RA: most intra-axial tumors are located in the white matter; intra- vs extra-axial localisation is the first step. Bulakbasi 2019: IDH-mutant low-grade gliomas are usually located in the frontal lobe, followed by the temporal lobe.",
      ["RA_SYSTEMATIC", "BULAKBASI2019"],
      "Location is typical, not universal (other lobes, deep or infratentorial sites occur); metastases and other intra-axial lesions share this location.",
      VIEW),
    C("D.0.ill_defined_infiltrative_margin", G,
      "A lesion whose margins are often poorly defined, blending gradually into adjacent white matter without a clear interface with surrounding brain.",
      "lesion boundary", [M, P],
      "Diffusely infiltrating growth lacks the sharp tumor-brain interface typical of a circumscribed extra-axial or sellar mass.",
      "Bulakbasi 2019: gliomas show diffuse infiltration of adjacent brain structures irrespective of grade, and demonstrating this infiltration is important for diagnosis. RA: astrocytomas spread along white matter tracts and do not respect lobar boundaries.",
      ["BULAKBASI2019", "RA_SYSTEMATIC"],
      "Some gliomas (e.g. IDH-mutant 1p/19q non-codeleted astrocytomas) can look relatively well defined (Bulakbasi 2019); hence qualified with 'often'.",
      VIEW + "; margin conspicuity is sequence dependent (best on T2/FLAIR)"),
    C("D.0.grey_matter_around_lesion", G,
      "Abnormal tissue expanding the involved gyri and white matter from within, with cortical grey matter persisting around the lesion rather than displaced away.",
      "relationship with surrounding brain tissue (intra- vs extra-axial sign)", [M],
      "Grey matter wrapping the lesion indicates an intra-axial origin, whereas an extra-axial mass pushes the grey matter away from the skull.",
      "RA: grey matter on the sides of a lesion indicates an intra-axial location; if the lesion were extra-axial the grey matter would have been pushed away (worked example of an intra-axial tumor mimicking a falcine extra-axial mass).",
      ["RA_SYSTEMATIC"],
      "Requires the lesion-cortex interface to be in the slice; cortical involvement can be subtle and some extra-axial masses thin the cortex.",
      VIEW),
    C("D.0.corpus_callosum_midline_crossing", G,
      "Abnormal tissue that may extend through the corpus callosum across the midline into the opposite cerebral hemisphere.",
      "anatomical landmark / spread pattern", [M, P, N],
      "Spread through callosal white matter tracts is a parenchymal pattern; extra-axial masses cross the midline along the meninges instead, and sellar masses stay below the brain.",
      "RA: glioblastoma frequently crosses the midline by infiltrating the white matter tracts of the corpus callosum; a meningioma crosses only by spreading along the meninges.",
      ["RA_SYSTEMATIC"],
      "Present only in a minority of gliomas, mainly high grade; lymphoma and demyelinating lesions can also involve the corpus callosum.",
      VIEW + "; best seen on axial or coronal slices through the corpus callosum"),
    C("D.0.irregular_rim_central_necrosis", G,
      "A heterogeneous hemispheric mass that may show an irregular thick rim surrounding a darker central necrotic or cystic core.",
      "lesion morphology / internal structure", [M, P],
      "An irregular rim with central necrosis contrasts with the typically uniform, homogeneous appearance of dural-based extra-axial masses.",
      "Bulakbasi 2019: IDH-wildtype diffuse astrocytomas more often show contrast enhancement with intratumoral necrosis and peritumoral edema. RA: enhancement in glioblastoma is usually more irregular; example of a GBM with a central cystic component.",
      ["BULAKBASI2019", "RA_SYSTEMATIC"],
      "Mostly a high-grade pattern; many lower-grade gliomas are solid and non-enhancing (Bulakbasi 2019). Metastases and abscesses can show ring patterns; meningiomas occasionally have necrosis (Watts 2014). Pituitary macroadenomas can contain cystic or hemorrhagic areas (Endotext).",
      VIEW + "; rim conspicuity is strongest after contrast; necrosis also visible on T2"),
    C("D.0.mild_mass_effect_for_size", G,
      "A large region of abnormal brain tissue that causes relatively mild displacement of surrounding structures for its size, reflecting infiltrative growth.",
      "relationship with surrounding brain tissue / mass effect", [M],
      "Infiltrative intra-axial growth produces less mass effect for its size than expansile extra-axial masses.",
      "RA: primary brain tumors often have less mass effect for their size than expected because of infiltrative growth, unlike meningiomas or schwannomas, which have more mass effect due to expansile growth.",
      ["RA_SYSTEMATIC"],
      "Relative, size-dependent judgement; high-grade gliomas with edema can produce marked mass effect and midline shift (RMC example).",
      VIEW),
    # ---------------- meningioma (1)
    C("D.1.broad_dural_base", M,
      "A rounded extra-axial mass with a broad base attached to the dura along the inner skull surface or the falx.",
      "lesion center / extra-axial dural attachment", [G, P, N],
      "Dural attachment places the lesion outside the brain parenchyma and away from the sellar center.",
      "Watts 2014: meningiomas typically have a broad-based dural attachment. RA: a broad dural base is a sign of extra-axial origin, typically seen in meningiomas.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Other extra-axial lesions (e.g. dural metastases, lymphoma) can be dural based; intraventricular meningiomas lack a convexity dural base (Watts 2014).",
      VIEW),
    C("D.1.csf_cleft", M,
      "A thin rim of cerebrospinal fluid or trapped cortical vessels separating the mass from the underlying brain cortex.",
      "lesion boundary / tumor-brain interface", [G],
      "A CSF/vessel cleft between mass and cortex indicates an extra-axial lesion, unlike an intra-axial mass surrounded by brain.",
      "Watts 2014: a CSF cleft between tumour and underlying cortex suggests an extra-axial location; the cleft may contain CSF or entrapped cortical vessels. RA: CSF cleft illustrated as a typical extra-axial sign.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Not always visible: small lesions, slice position and adjacent edema can hide it; loss of the cleft can occur with brain invasion.",
      VIEW + "; best on T2-weighted images"),
    C("D.1.inward_cortical_displacement", M,
      "A mass compressing the brain from outside, pushing the cortical grey matter inward and widening the adjacent subarachnoid space.",
      "relationship with surrounding brain tissue", [G],
      "Expansile extrinsic compression displaces cortex inward, the opposite of intra-axial expansion of gyri.",
      "Watts 2014: if sufficiently large, meningiomas cause inward displacement of the cortical grey matter. RA: the subarachnoid space is widened because an extra-axial lesion pushes the brain away; grey matter lies between lesion and white matter.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Small lesions may not deform the cortex; other extra-axial masses share this sign.",
      VIEW),
    C("D.1.circumscribed_homogeneous", M,
      "A smoothly marginated, well-circumscribed mass with fairly uniform internal signal and, when contrast is given, typically avid homogeneous enhancement.",
      "lesion boundary and morphology", [G],
      "A sharp margin and uniform appearance contrast with ill-defined or necrotic intra-axial masses.",
      "Watts 2014: meningiomas typically show avid homogeneous enhancement; figures describe well-circumscribed homogeneously enhancing masses. RA: extra-axial tumors lack a blood-brain barrier, so most enhance homogeneously.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Heterogeneity occurs with necrosis, calcification, cysts or atypical subtypes (Watts 2014); pituitary macroadenomas can also be circumscribed and homogeneous (Endotext).",
      VIEW + "; enhancement statement applies only to contrast-enhanced images"),
    C("D.1.dural_tail", M,
      "A tapering strip of thickened dura extending away from the edge of the mass along the adjacent meningeal surface.",
      "anatomical landmark / dural relationship", [G, P],
      "A dural tail favors a dura-based extra-axial mass rather than a parenchymal or intrasellar lesion.",
      "Watts 2014: MRI may identify the dural tail (dural enhancement extending away from the lesion); common in meningiomas but not specific (also metastases, glial tumours, lymphoma). RA: dural tail of enhancement typical of meningiomas.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Not specific and not always present; essentially requires contrast-enhanced imaging.",
      VIEW + "; contrast-enhanced T1 required for conspicuity"),
    C("D.1.convexity_falx_sphenoid_location", M,
      "A mass along the cerebral convexity, parasagittal falx or sphenoid wing, sometimes with thickening of the adjacent skull bone.",
      "anatomical localization / bony relationship", [G, P],
      "Typical sites are on the brain surface and dural reflections, away from lobar white matter and the sellar center; adjacent hyperostosis indicates a dura-bone origin.",
      "Watts 2014: most common locations are the parasagittal convexity, lateral convexity, sphenoid wing, middle cranial fossa and olfactory groove; hyperostosis is most common with skull-base and anterior fossa tumours. RA: hyperostosis of adjacent bone as an extra-axial sign.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Meningiomas also occur in suprasellar, intraventricular and other sites (Watts 2014), which can overlap the sellar region; bone thickening is often not visible on MRI.",
      VIEW),
    # ---------------- pituitary (2)
    C("D.2.sellar_center", P,
      "A mass centered within the sella turcica at the skull base, below the brain and between the cavernous sinuses.",
      "lesion center / anatomical localization", [G, M, N],
      "A sellar-centered lesion lies below the cerebral hemispheres, unlike lobar intra-axial or convexity dural-based masses; lesion-free studies show only a small gland.",
      "Endotext: the pituitary gland sits within the sella turcica, bounded laterally by the cavernous sinuses; pituitary adenomas are by far the most common mass lesion of the sella and parasellar region.",
      ["EVANSON_ENDOTEXT"],
      "Other sellar lesions (e.g. craniopharyngioma, Rathke cleft cyst, sellar-region meningioma) share the location; axial slices above the sella will not show it.",
      VIEW + "; sagittal and coronal midline slices are most informative"),
    C("D.2.expanded_sella_floor_remodeling", P,
      "An enlarged sella turcica with expansion, remodeling or depression of the bony sellar floor by an intrasellar mass.",
      "structural abnormality / bony landmark", [M, N],
      "Sellar enlargement indicates a mass arising within the fossa, unlike a suprasellar or convexity extra-axial mass or a normal-sized sella.",
      "Endotext: in macroadenoma figures the sella is enlarged; local remodeling or depression of the sellar floor is also a useful feature to identify microadenomas.",
      ["EVANSON_ENDOTEXT"],
      "Small lesions may not change the sella; empty sella and other intrasellar lesions also expand it.",
      VIEW + "; best on sagittal or coronal midline slices"),
    C("D.2.suprasellar_waist", P,
      "A mass rising from the sella into the suprasellar cistern with a waisted, figure-of-eight outline at the diaphragma sellae.",
      "lesion morphology / anatomical landmark", [G, M],
      "A waist at the diaphragma sellae indicates upward growth from within the sella, a configuration not expected for hemispheric or convexity masses.",
      "Endotext: macroadenomas with a large suprasellar component characteristically show 'waisting' as they pass through the diaphragma sellae.",
      ["EVANSON_ENDOTEXT"],
      "Only in lesions with substantial suprasellar extension; depends on coronal or sagittal plane.",
      VIEW + "; coronal or sagittal plane needed"),
    C("D.2.optic_chiasm_elevation", P,
      "A sellar mass extending upward that elevates, stretches or compresses the optic chiasm above the pituitary fossa.",
      "relationship with anatomical landmark", [G, N],
      "Upward displacement of the chiasm from below is specific to the sellar region and absent in lesion-free studies.",
      "Endotext: macroadenomas extend superiorly into the suprasellar cistern and impinge on the optic nerves/chiasm; the chiasm is seen stretched and deformed over the adenoma surface.",
      ["EVANSON_ENDOTEXT"],
      "Requires suprasellar extension and a slice through the chiasm; suprasellar meningiomas and craniopharyngiomas can also affect the chiasm.",
      VIEW + "; coronal or sagittal plane needed"),
    C("D.2.cavernous_sinus_extension", P,
      "A sellar mass extending laterally to deform or surround the cavernous sinus and the internal carotid artery beside the pituitary fossa.",
      "relationship with anatomical landmark", [G, M],
      "Lateral growth from the sella into the cavernous sinus differs from hemispheric parenchymal spread; parasellar meningiomas are the main overlap.",
      "Endotext: lateral growth of a macroadenoma deforms the cavernous sinus and adenomas can invade it; tumor lateral to the cavernous carotid artery indicates cavernous sinus involvement.",
      ["EVANSON_ENDOTEXT"],
      "Present only in a subset; parasellar meningiomas can also involve the cavernous sinus (RA example of a cavernous-region meningioma).",
      VIEW + "; best on coronal images"),
    C("D.2.focal_intraglandular_lesion", P,
      "A small focal region of differing signal within the pituitary gland, with asymmetric gland contour or focal remodeling of the sellar floor.",
      "lesion morphology (small intrasellar lesion)", [N],
      "Covers small lesions confined to the gland, distinguishing them from a uniformly small gland without focal abnormality.",
      "Endotext: microadenomas are confined to the sella and are sometimes identified as an area of lower T1 signal than normal pituitary tissue; local remodeling of the sellar floor helps identify them.",
      ["EVANSON_ENDOTEXT"],
      "Often subtle and frequently only visible on dedicated dynamic contrast imaging; may be invisible on a single 2D slice; the BTMRI pituitary label is not assumed to be any particular size or subtype.",
      VIEW + "; dedicated coronal pituitary imaging improves visibility"),
    # ---------------- normal brain (3)
    C("D.3.midline_symmetry", N,
      "Symmetric cerebral hemispheres with the falx and septum pellucidum lying in the midline without lateral displacement.",
      "structural symmetry / midline landmark", [G, M],
      "Mass lesions can displace midline structures; a centered midline is typical of a lesion-free study.",
      "StatPearls: the falx cerebri spans the length of the hemispheres in the longitudinal fissure; uncompensated mass effect from tumor displaces brain under the falx. RMC: space-occupying lesions progress to displacement of midline structures.",
      ["STATPEARLS_SUBFALCINE", "RMC_MASS_EFFECT"],
      "A centered midline does not exclude a lesion (small, sellar or infiltrative lesions may not shift the midline); head tilt can mimic asymmetry.",
      VIEW + "; most applicable to axial and coronal slices"),
    C("D.3.preserved_sulcal_pattern", N,
      "Cortical gyri and sulci with a regular pattern over both hemispheres, the sulci containing visible cerebrospinal fluid without focal effacement.",
      "relationship with surrounding brain tissue / mass effect absence", [G, M],
      "Sulcal effacement adjacent to a lesion is an early mass-effect sign; preserved sulci favor a lesion-free slice.",
      "RMC: effacement of sulci adjacent to a lesion is the first stage of mass effect; illustrated by comparison with the contralateral side showing normal sulci.",
      ["RMC_MASS_EFFECT"],
      "Absence of sulcal effacement does not prove the absence of a lesion; sulcal prominence varies with age and slice level. Source is CT-based; the anatomical sign is modality-independent.",
      VIEW),
    C("D.3.symmetric_uncompressed_ventricles", N,
      "Lateral ventricles of symmetric size and shape with smooth contours that are not compressed, effaced or displaced.",
      "anatomical landmark (ventricular system)", [G, M],
      "Ventricular effacement and displacement follow mass effect; symmetric ventricles are expected in a lesion-free brain.",
      "RMC: sulcal effacement is followed by partial or complete effacement of the adjacent ventricles, then midline displacement.",
      ["RMC_MASS_EFFECT"],
      "Mild ventricular asymmetry is a common normal variant; small lesions do not affect the ventricles. Source is CT-based.",
      VIEW + "; ventricles are not present on all slice levels"),
    C("D.3.continuous_parenchyma_grey_white", N,
      "Continuous brain parenchyma with a preserved boundary between cortical grey matter and underlying white matter and no focal region of abnormal signal.",
      "lesion absence / parenchymal integrity", [G],
      "Intra-axial masses replace or expand white matter and disturb the grey-white relationship; an intact, uniform parenchyma is typical of a lesion-free slice.",
      "RA: localisation relies on the grey matter-white matter relationship around a lesion; most intra-axial tumors are located in the white matter. Bulakbasi 2019: diffuse gliomas produce signal abnormality infiltrating white matter.",
      ["RA_SYSTEMATIC", "BULAKBASI2019"],
      "Inferred as the absence of documented lesion signs, not from a source describing normal anatomy; subtle infiltrative lesions may be invisible on some sequences.",
      VIEW + "; grey-white contrast depends on sequence"),
    C("D.3.small_gland_in_unexpanded_sella", N,
      "A small pituitary gland sitting within a cup-shaped sella, with a thin midline stalk and a clear fluid space below the optic chiasm.",
      "anatomical landmark (sellar region)", [P],
      "A small gland in a normal-sized sella with a clear suprasellar space contrasts with an expanded sella or a mass extending upward to the chiasm.",
      "Endotext: the gland sits in the cup-shaped sella turcica; above it lies a CSF space containing the optic chiasm; the stalk connects the gland to the hypothalamus; gland height normally varies with sex, adolescence and pregnancy.",
      ["EVANSON_ENDOTEXT"],
      "Physiological enlargement occurs in adolescence and pregnancy; the sellar region is absent on most axial slices.",
      VIEW + "; midline sagittal or coronal slice needed"),
    C("D.3.smooth_brain_surface_no_dural_mass", N,
      "A smooth brain surface closely following the inner skull and dura, with thin meninges and no mass arising from the dural lining.",
      "extra-axial space / dural relationship", [M],
      "Contrasts with a dura-based mass, CSF cleft or inward cortical displacement along the brain surface.",
      "Watts 2014 and RA describe extra-axial dural-based masses with a broad dural base, CSF cleft and inward cortical displacement; their absence characterises the expected brain-surface appearance.",
      ["WATTS2014", "RA_SYSTEMATIC"],
      "Inferred as the absence of documented extra-axial signs; does not prove absence of disease; small dural lesions can be missed on a single slice.",
      VIEW),
]

PAIRS = [
    (G, M, "Intra-axial (inside parenchyma, grey matter around lesion, gyral expansion) vs extra-axial (broad dural base, CSF cleft, inward cortical displacement, widened subarachnoid space); ill-defined infiltrative vs well-circumscribed margin; irregular rim/necrosis vs homogeneous; mild vs pronounced mass effect for size; corpus callosum crossing vs meningeal spread",
     "Lesion center, boundary, relation to cortex/dura", "Large meningiomas with edema can obscure the cortex; some gliomas look circumscribed; dural tail not specific (Watts 2014)", "RA_SYSTEMATIC; WATTS2014; BULAKBASI2019"),
    (G, P, "Hemispheric white matter (often frontal/temporal) vs sella turcica at the skull base; spread through white matter/corpus callosum vs expansion of the sella, suprasellar waist, chiasm elevation and cavernous sinus extension",
     "Anatomical localization and landmarks", "Rare hypothalamic/optic pathway gliomas lie near the sella; axial slices above the sella cannot show sellar features", "RA_SYSTEMATIC; BULAKBASI2019; EVANSON_ENDOTEXT"),
    (G, N, "Focal intra-axial abnormal tissue with expanded gyri, poorly defined margins, possible necrosis and mass effect vs continuous parenchyma, symmetric hemispheres, preserved sulci and ventricles",
     "Structural abnormality / parenchymal integrity", "Absence of mass effect does not prove a normal brain; small or subtle lesions and slice selection", "RA_SYSTEMATIC; BULAKBASI2019; RMC_MASS_EFFECT; STATPEARLS_SUBFALCINE"),
    (M, P, "Convexity/parasagittal/sphenoid-wing dural-based mass with CSF cleft and dural tail vs mass centered in and expanding the sella with suprasellar waisting, chiasm elevation and cavernous sinus extension",
     "Lesion center and relation to sella/dura", "Suprasellar and parasellar meningiomas overlap the sellar region (Watts 2014, Endotext, RA); both can be homogeneous and circumscribed", "WATTS2014; EVANSON_ENDOTEXT; RA_SYSTEMATIC"),
    (M, N, "Extra-axial dural-based mass with inward cortical displacement and possible hyperostosis vs a smooth brain surface following the dura, symmetric midline and uncompressed sulci/ventricles",
     "Extra-axial space and mass effect", "Small dural lesions may cause no mass effect; absence of a visible mass does not prove normality", "WATTS2014; RA_SYSTEMATIC; RMC_MASS_EFFECT"),
    (P, N, "Sellar mass with enlarged sella, floor remodeling, suprasellar extension, chiasm elevation or focal intraglandular lesion vs a small gland in a cup-shaped, unexpanded sella with a clear suprasellar fluid space",
     "Sellar region anatomy", "Physiological gland enlargement (adolescence, pregnancy); microadenomas are subtle; most axial slices do not include the sella", "EVANSON_ENDOTEXT"),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate():
    errs = []
    if sha(OLD_BANK) != OLD_SHA:
        errs.append("old bank sha mismatch")
    if len(BANK) != 24:
        errs.append("count != 24")
    for c in range(4):
        if sum(x["applicable_classes"] == [c] for x in BANK) != 6:
            errs.append(f"class {c} != 6")
    texts = [x["description"] for x in BANK]
    if len(set(texts)) != 24 or len({x["concept_id"] for x in BANK}) != 24:
        errs.append("duplicate text/id")
    for x in BANK:
        n = len(x["description"].split())
        if not 12 <= n <= 30:
            errs.append(f"{x['concept_id']} word count {n}")
        low = x["description"].lower()
        for w in FORBIDDEN_NAMES:
            if re.search(r"\b" + re.escape(w) + r"\b", low):
                errs.append(f"{x['concept_id']} contains class/disease name '{w}'")
    if errs:
        raise SystemExit("BANK VALIDATION FAILED: " + "; ".join(errs))


def main():
    validate()
    out = HERE / "SELECTED_KNOWLEDGE.json"
    if out.exists():
        raise SystemExit(f"Refusing to overwrite frozen bank {out}")
    today = date.today().isoformat()
    prov = {"author": "Claude (Anthropic), model claude-opus-5-5, authored in a Claude Code session", "date": today,
            "method": "differential-diagnosis-first authoring from open-access literature read in this session; "
                      "no LLM API call, no sampling parameters, no image/label/metric/VAL/TEST input",
            "clinical_expert_validation": False, "GPT4": False}
    diag = []
    for x in BANK:
        diag.append({**x, "knowledge_level": "S_specific", "semantic_family": "specific", "bank": "S_specific",
                     "verification_status": "literature_supported_self_reviewed_not_expert_validated",
                     "accepted": True, "primary_eligible": True, "name_free": True,
                     "evidence_sources": [{"source_id": s, **SRC[s]} for s in x["source_ids"]],
                     "generator_provenance": prov,
                     "encoded_field": "description"})
    bank = {"schema_note": "Same top-level layout as research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json; only the "
                           "'diagnostic' pool exists. Only the 'description' field is encoded; every other field is metadata.",
            "class_map": {str(i): n for i, n in enumerate(CLASSNAMES)},
            "diagnostic": diag}
    out.write_text(json.dumps(bank, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with (HERE / "DIFFERENTIAL_DIAGNOSIS_MATRIX.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_a", "class_b", "mri_observable_distinctions", "primary_axes", "overlaps_and_exceptions",
                    "sources", "bank_concepts_class_a", "bank_concepts_class_b"])
        for a, b, d, ax, ov, s in PAIRS:
            ca = [x["concept_id"] for x in BANK if x["applicable_classes"] == [a] and b in x["competing_class_ids"]]
            cb = [x["concept_id"] for x in BANK if x["applicable_classes"] == [b] and a in x["competing_class_ids"]]
            w.writerow([CLASSNAMES[a], CLASSNAMES[b], d, ax, ov, s, "; ".join(ca), "; ".join(cb)])
    man = {"bank": "discriminative_medical_bank_v1", "dataset": "BTMRI", "class_map": bank["class_map"],
           "class_map_source": "experiments/ccpl_parameter_efficient_v1/pe_common.py CLASSNAMES (validated against split rows)",
           "description_counts": {n: 6 for n in CLASSNAMES}, "total_descriptions": 24,
           "files": {n: sha(HERE / n) for n in ("SELECTED_KNOWLEDGE.json", "DIFFERENTIAL_DIAGNOSIS_MATRIX.csv", "build_bank.py")},
           "selected_knowledge_sha256": sha(out),
           "reference_bank": {"path": str(OLD_BANK.relative_to(ROOT)), "sha256": OLD_SHA, "modified": False,
                              "use": "read as a reference for strengths/weaknesses; no text copied verbatim"},
           "sources": SRC, "generation_provenance": prov,
           "selection_inputs_excluded": ["training accuracy", "historical prediction errors", "VAL images/labels", "TEST data"],
           "frozen_before_training": True, "frozen_utc_date": today, "clinical_expert_validation": False}
    (HERE / "BANK_MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    print("WROTE", out, man["selected_knowledge_sha256"])


if __name__ == "__main__":
    main()
