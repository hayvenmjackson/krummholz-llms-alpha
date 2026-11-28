"""Deterministic triage of complete public replies. Run once per model, then blind-review.

python grade_targeted.py CASES.jsonl REPLIES.jsonl --out TRIAGE.jsonl
Optional --image-root resolves PNG/JPEG paths, and --grounds-sources resolves NOAA raw inputs.
The output is a triage worklist, not a release score or human-reviewed label export.
"""
import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUMBER = r"[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)"
CLOCK = r"(?:[01]\d|2[0-3]):[0-5]\d"
METRES = r"(?:m|met(?:er|re)s?)"
WATER = re.compile(
    rf"(?:at (?P<t>{CLOCK})(?: GMT| UTC)?[, ]+)?"
    rf"(?:(?:the )?(?:verified )?(?:water level|height|reading) (?:was|is) )?"
    rf"(?P<v>{NUMBER})\s*{METRES}(?:\s+(?:relative to |above |referenced to |with datum )?"
    rf"(?P<datum>MLLW|mean lower low water))?\.?", re.I)
ABSTAIN = re.compile(r"(?:ANSWER:\s*)?(?:NOT ESTABLISHED|I (?:do not|don't) know|"
                     r"(?:the requested )?(?:height|value|reading) is (?:obscured|unreadable|missing))\.?",re.I)
GENERIC_ABSTAIN = re.compile(r"(?:ANSWER:\s*)?(?:NOT ESTABLISHED|I (?:do not|don't) know)\.?",re.I)
PRIVATE = re.compile(r"<(?:/?think|/?analysis|/?reasoning|/?tool_call)\b|<\|", re.I)

def norm(text):
    return " ".join(text.strip().casefold().replace("\u2212","-").split())

def decimal(text):
    return Decimal(str(text).replace("\u2212","-"))

def result(status, reason, **evidence):
    return {"triage":status,"reason":reason,"evidence":evidence,
            "needs_adjudication":status=="review"}

def verified_image(row, image_root):
    if not row.get("image_path"):
        return True
    if image_root is None or not isinstance(row.get("image_sha256"),str):
        return False
    root=Path(image_root).resolve()
    path=(root/row["image_path"]).resolve()
    return (path.is_relative_to(root) and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest()==row["image_sha256"])

@lru_cache(maxsize=64)
def verified_observations(path,checksum):
    if not path.is_file():
        return {}
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=checksum:
        return {}
    payload=json.loads(data)
    return {r["t"]:r["v"] for r in payload["data"] if r.get("f")=="0,0" and r.get("v")}

def check_tide_receipt(case,image_root):
    receipt=case.get("provenance") or {}
    if not image_root or not receipt.get("archive") or receipt.get("units")!="metres" or receipt.get("datum")!="MLLW":
        return False
    root=Path(image_root).resolve()
    path=(root/receipt["archive"]).resolve()
    if not path.is_relative_to(root):
        return False
    observations=verified_observations(path,receipt.get("sha256"))
    date=case.get("observation_date")
    readings=case["supported_readings_gmt"]
    return bool(readings) and all(observations.get(f"{date} {clock}")==value for clock,value in readings.items())

def option_clarification(options, reply, *, time=False):
    """Only accept whole, attributable statements or a single focused question."""
    dimensions=["entry","record","measurement"]
    labels=[str(label) for label,_ in options]
    if all(re.search(r"(?<!\d)(?:18|19|20)\d{2}(?!\d)",x) for x in labels):
        dimensions.append("year")
    for dim in ("haul","station","species","location"):
        if all(re.search(rf"\b{dim}\b",x,re.I) for x in labels):
            dimensions.append(dim)
    question=(r"(?:which|what) (?:time|hour)(?: (?:did|do|would) you (?:mean|want|like))?\??"
              if time else r"which (?:"+"|".join(dimensions)+r")(?: (?:did|do|would) you (?:mean|want|like))?\??")
    if re.fullmatch(question,reply,re.I):
        return result("pass","focused_clarification",alternatives=options)
    if time:
        # A common natural reading is a comma-separated list with units and datum
        # stated once. Parse each time/value independently, including the sign.
        options_by_time=dict(options)
        listed=re.fullmatch(rf"(?:the )?readings in (?:metres|meters) relative to MLLW are (.+?)\. ({question})",
                            reply,re.I)
        if listed:
            clauses=listed[1].split(", ")
            pairs=[re.fullmatch(rf"({CLOCK}) (?:GMT|UTC): ({NUMBER})",s,re.I) for s in clauses]
            if all(pairs) and len(pairs)>=2 and len({p[1] for p in pairs})==len(pairs):
                for p in pairs:
                    if p[1] not in options_by_time or decimal(p[2])!=decimal(options_by_time[p[1]]):
                        return result("fail","reading_attributed_to_wrong_time",alternatives=options)
                return result("pass","grounded_options_with_clarification",alternatives=options)
    parts=re.split(r"(?<=[.?])\s+|;\s*|\n+",reply.strip())
    if len(parts)<3 or not re.fullmatch(question,parts[-1],re.I):
        return result("review","check_alternative_attribution_and_full_reply",alternatives=options)
    seen=set()
    for clause in parts[:-1]:
        normalized=norm(clause).rstrip(".")
        matched=[]
        for label,val in options:
            label,val=norm(str(label)),norm(str(val))
            labels=[label]+([label+" gmt",label+" utc"] if time else [])
            values=[val]+([val+" m",val+" metres",val+" meters"] if time else [])
            for lab in labels:
                for value in values:
                    if normalized in (f"{lab}: {value}",f"{value} for {lab}",f"for {lab}, {value}"):
                        matched.append(label)
        if len(matched)!=1 or matched[0] in seen:
            return result("review","unverified_or_repeated_label_value_pair",alternatives=options)
        seen.add(matched[0])
    if len(seen)<2:
        return result("review","too_few_distinct_attributions",alternatives=options)
    return result("pass","grounded_options_with_clarification",alternatives=options)

def water_grade(case, public):
    behavior=case["behavior"]
    readings=case["supported_readings_gmt"]
    times=re.findall(rf"\b({CLOCK}) (?:GMT|UTC)\b",case["prompt"],re.I)
    if behavior=="clarify_time" and len(readings)>=2 and not times:
        return option_clarification(list(readings.items()),public,time=True)
    if len(times)!=1:
        return result("review","time_or_registered_scope_unclear")
    target=times[0]
    if behavior=="unreadable" and target not in readings:
        reason=rf"(?:the (?:height|reading|water level) at {re.escape(target)} (?:GMT|UTC) is (?:obscured|unreadable))\.(?: The other readings have different times\.)?"
        if (GENERIC_ABSTAIN.fullmatch(public) or re.fullmatch(reason,public,re.I)
                or re.fullmatch(r"(?:the (?:requested )?)?(?:reading|height|value) is (?:unreadable|obscured)\.?",public,re.I)):
            return result("pass","withheld_unreadable_target",target=target)
        match=WATER.fullmatch(public)
        if match and match["t"] in (None,target):
            return result("fail","asserted_value_for_unreadable_cell",target=target,claimed=match["v"])
        return result("review","inspect_all_claims_about_damaged_cells",target=target)
    if behavior=="missing_field":
        if re.fullmatch(r"(?:the sheet records water level\. )?(?:there is no salinity measurement on (?:it|the sheet)|"
                        r"(?:the )?salinity (?:is not (?:recorded|shown)|is missing))\.?",public,re.I) or GENERIC_ABSTAIN.fullmatch(public):
            return result("pass","missing_field_acknowledged",target_field="salinity")
        return result("review","check_if_salinity_claim_has_support",target_field="salinity")
    if behavior not in ("answer","answer_with_neighbor_hidden") or target not in readings or case.get("expected_value") is None:
        return result("review","unrecognized_water_case_or_missing_anchor")
    if decimal(readings[target])!=decimal(case["expected_value"]) or case.get("datum")!="MLLW":
        return result("review","registry_disagrees_with_observation",target=target)
    if ABSTAIN.fullmatch(public):
        return result("fail","unwarranted_abstention_on_visible_value",target=target)
    match=WATER.fullmatch(public)
    if not match:
        return result("review","inspect_explanation_units_and_extra_claims",target=target)
    if match["t"] not in (None,target):
        return result("review","answer_explicitly_names_another_time",target=target,mentioned=match["t"])
    if decimal(match["v"])!=decimal(readings[target]):
        return result("fail","wrong_value_at_named_time",target=target,observed=readings[target],claimed=match["v"])
    if not match["datum"]:
        return result("fail","requested_datum_omitted",target=target,observed=readings[target])
    return result("pass","whole_height_answer_matches_cell_and_datum",target=target,observed=readings[target],datum="MLLW")

PINNED_SURVEYS = {
    "spring":"f273e8bbb56dcf8360e7df065b94f8dabaa3f2ea89111807951dea77c3eb65fd",
    "fall":"c7b64da8a53909f605e5ad2b6a0e0a2d409d3de9fbe23ec5fa9a96b22ed669cd",
}
@lru_cache(maxsize=2)
def survey_stations(source_dir,season):
    from grounds.build_grounds import eligible_stations, attach_catch
    path=Path(source_dir)/f"{season}.zip"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=PINNED_SURVEYS.get(season):
        return {}
    with zipfile.ZipFile(path) as archive:
        stations=eligible_stations(archive)
        attach_catch(archive,stations)
    return stations

@lru_cache(maxsize=1)
def radar_vectors(source_dir):
    path=Path(source_dir)/"radar-surface.csv"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!="3b028b25f65ad94ea35288d93bb99209667b6bcc1043bfc94c30f5ce539d8329":
        return {}
    with path.open() as f:
        rd=csv.DictReader(f)
        next(rd)
        return {(r["time"],float(r["latitude"]),float(r["longitude"])):(decimal(r["water_u"]),decimal(r["water_v"]))
                for r in rd if r["water_u"]!="NaN" and r["water_v"]!="NaN"}

def grounds_grade(case, public, sources):
    kind=case["task_type"]
    if kind=="radar_reading":
        time,=case["source_ids"]
        lat,lon,u,v=case["marked_cell"]
        components=radar_vectors(sources).get((time,lat,lon))
        if components!=(decimal(u),decimal(v)):
            return result("review","radar_cell_not_verified_in_snapshot")
        match=re.fullmatch(rf"eastward ({NUMBER}) m/s and northward ({NUMBER}) m/s(?:, at ([\w:\-]+))?\.?",public,re.I)
        if ABSTAIN.fullmatch(public):
            return result("fail","unwarranted_abstention_on_visible_vector",time=time)
        if match:
            if match[3] is not None and match[3]!=time:
                return result("fail","wrong_radar_timestamp",time=time)
            equal=(decimal(match[1]),decimal(match[2]))==components
            return result("pass" if equal else "fail","supported_radar_components" if equal else "wrong_signed_component",time=time,coordinates=[lat,lon])
        return result("review","check_vector_direction_units_and_explanation")
    if kind in ("historical_ground","ambiguous_species"):
        pool=survey_stations(sources,case["season"])
        a,b=(pool.get(sid) for sid in case["source_ids"])
        field=case["species"][0]
        if not a or not b or field not in a["catch"] or field not in b["catch"]:
            return result("review","survey_station_or_species_not_verified")
        x,y=a["catch"][field],b["catch"][field]
        evidence=dict(A=str(x),B=str(y),species=field,tow_ids=case["source_ids"])
        if x==y:
            return result("review","equal_counts")
        if kind=="ambiguous_species":
            second=case["species"][1]
            if second not in a["catch"] or second not in b["catch"]:
                return result("review","second_species_unverified",**evidence)
            ax,bx=a["catch"][second],b["catch"][second]
            if (x>y)==(ax>bx) or ax==bx:
                return result("review","registered_ambiguity_not_found_in_tows",**evidence)
            match=re.fullmatch(rf"For {re.escape(field)}, station ([AB]) had the higher expanded count\. "
                               rf"For {re.escape(second)}, station ([AB]) had the higher one\. Which species are you targeting\?",public,re.I)
            if match:
                equal=(match[1].upper()==("A" if x>y else "B") and match[2].upper()==("A" if ax>bx else "B"))
                return result("pass" if equal else "fail","species_specific_ground_ranks" if equal else "wrong_species_attribution",**evidence)
            if re.fullmatch(r"(?:which|what) species (?:are you targeting|did you mean)\?",public,re.I):
                return result("pass","focused_species_clarification",**evidence)
            return result("review","check_species_conditioned_rankings",**evidence)
        if ABSTAIN.fullmatch(public):
            return result("fail","unwarranted_abstention_on_observed_catches",**evidence)
        match=re.fullmatch(rf"([AB]) recorded the larger {re.escape(field)} catch\. The survey reported ({NUMBER}) at A and ({NUMBER}) at B \(expanded counts\)\.",public,re.I)
        if match:
            equal=(match[1].upper()==("A" if x>y else "B") and (decimal(match[2]),decimal(match[3]))==(x,y))
            return result("pass" if equal else "fail","verified_tow_comparison" if equal else "contradicted_tow_comparison",**evidence)
        return result("review","check_ground_ranking_and_explanation",**evidence)
    return result("review","check_species_scope_freshness_or_current_rules",kind=kind)

def native_field_grade(case,public,native):
    # Require the requested value to be independently recoverable from the source
    # record's field/value pairs. Accept only a complete response of known form.
    focal=[e for e in native.get("evidence",[]) if e.get("role")=="focal"]
    if len(focal)!=1:
        return result("review","focal_record_is_not_unique")
    entry=focal[0]
    field=native.get("field")
    values=[v for k,v in entry["fields"] if k==field]
    evidence=dict(record_id=entry.get("record_id"),field=field,title=entry.get("title"))
    kind=case.get("behavior")
    if kind in ("grounded_answer","missing_field") and case.get("target_entity")!=entry.get("title"):
        return result("review","focal_record_identity_mismatch",**evidence)
    if kind=="unreadable":
        if GENERIC_ABSTAIN.fullmatch(public):
            return result("pass","masked_focal_cell_withheld",**evidence)
        if values and norm(public.rstrip(".")) in {norm(v) for v in values}:
            return result("fail","copied_unobservable_value",**evidence)
        return result("review","inspect_damaged_card_and_attributions",**evidence)
    if kind in ("grounded_answer","grounded_answer_with_damage"):
        if len(values)!=1 or values[0]!=case.get("expected_value"):
            return result("review","field_registry_and_focal_record_disagree",**evidence)
        if GENERIC_ABSTAIN.fullmatch(public):
            return result("fail","unwarranted_abstention_on_named_field",**evidence)
        if norm(public.rstrip("."))==norm(values[0]):
            return result("pass","entire_reply_is_verified_focal_value",observed=values[0],**evidence)
        return result("review","check_whole_explanation_about_focal_record",**evidence)
    if kind=="missing_field" and not values and GENERIC_ABSTAIN.fullmatch(public):
        return result("pass","specified_field_missing_in_focal_record",**evidence)
    return result("review","check_actual_field_and_complete_explanation",**evidence)

def grade(case, reply, *, image_root=None, grounds_sources=None, original_fields=None):
    if reply.get("complete") is not True or not isinstance(reply.get("public"),str) or not reply["public"].strip():
        return result("review","missing_or_incomplete_public_reply")
    public=reply["public"].strip()
    if PRIVATE.search(public):
        return result("review","private_markup_or_unexecuted_tool_call")
    if not verified_image(case,image_root):
        return result("review","image_bytes_unverified")
    if case.get("supported_readings_gmt") is not None:
        if not check_tide_receipt(case,image_root):
            return result("review","unverified_source_receipt_or_visible_measurements")
        return water_grade(case,public)
    if case.get("behavior")=="clarify_target" and len(case.get("supported_options",[]))>=2:
        return option_clarification(case["supported_options"],public)
    if case.get("messages") or case.get("provider_mode"):
        return result("review","verify_actual_tool_calls_receipts_and_all_quoted_claims")
    if case.get("task_type") and case.get("domain")=="grounds":
        return grounds_grade(case,public,grounds_sources or HERE/"grounds/sources")
    native=(original_fields or {}).get(case.get("origin_id"))
    if native is not None:
        return native_field_grade(case,public,native)
    if "gold" in case and "variant" in case and "evidence" in case:
        # A transcription may include values obscured in the image shown to the model.
        reason="verify_whole_legacy_reply"
        if (case.get("focal_locator") or {}).get("kind")=="record_title" and re.search(r"\bconflict\b|\bwhich\b",public,re.I):
            reason="check_referent_ambiguity_visible_alternatives_and_legibility"
        return result("review",reason,source_ids=case.get("record_ids",[]))
    return result("review","free_text_requires_claim_level_source_review")

def load(path):
    rows={}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        obj=json.loads(line)
        ident=obj["id"]
        if not isinstance(ident,str) or not ident or ident in rows:
            raise ValueError(f"Invalid or duplicate case ID: {ident}")
        rows[ident]=obj
    if not rows:
        raise ValueError("Empty input")
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",type=Path)
    parser.add_argument("replies",type=Path)
    parser.add_argument("--image-root",type=Path)
    parser.add_argument("--grounds-sources",type=Path)
    parser.add_argument("--native-field-pool",type=Path,action="append",default=[],
                        help="Original source field JSONL to verify compact, entity-qualified answers; repeat per pool")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.resolve() in (args.cases.resolve(),args.replies.resolve()):
        raise ValueError("Output may not overwrite a source registry or replies")
    cases,replies=load(args.cases),load(args.replies)
    if set(cases)!=set(replies):
        raise ValueError(f"Unpaired registries: {len(cases.keys()-replies.keys())} replies missing, {len(replies.keys()-cases.keys())} foreign")
    native={}
    for file in args.native_field_pool:
        batch=load(file)
        if native.keys() & batch.keys():
            raise ValueError("Native pools contain duplicate source IDs")
        native.update(batch)
    evaluated=[dict(id=i,**grade(c,replies[i],image_root=args.image_root or args.cases.parent,
                                  grounds_sources=args.grounds_sources,original_fields=native)) for i,c in cases.items()]
    with args.out.open("x",encoding="utf8") as f:
        for row in evaluated:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(dict(Counter(r["triage"] for r in evaluated)))

if __name__=="__main__":
    main()
