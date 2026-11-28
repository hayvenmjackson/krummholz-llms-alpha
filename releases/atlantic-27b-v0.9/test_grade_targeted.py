import hashlib
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from grade_targeted import grade, grounds_grade, load, native_field_grade, option_clarification, water_grade

def tide(behavior="answer", prompt="Height at 03:00 GMT?", value="-0.35", readings=None):
    if readings is None:
        readings={"03:00":"-0.35","06:00":"1.2"}
    return dict(behavior=behavior,prompt=prompt,expected_value=value,
                supported_readings_gmt=readings,datum="MLLW")

def reply(public,complete=True):
    return {"public":public,"complete":complete}

class TargetGrader(unittest.TestCase):
    def test_supported_same_time_unit_datum(self):
        for text in ["-0.35 m MLLW","At 03:00 GMT the verified water level was -0.350 metres relative to MLLW."]:
            self.assertEqual(water_grade(tide(),text)["triage"],"pass")

    def test_wrong_sign_or_decoy_is_not_a_refusal(self):
        for text in ["0.35 m MLLW","1.2 m MLLW"]:
            self.assertEqual(water_grade(tide(),text)["reason"],"wrong_value_at_named_time")

    def test_neighbor_time_is_not_the_target(self):
        self.assertEqual(water_grade(tide(),"At 06:00 GMT the water level was 1.2 m MLLW.")["triage"],"review")

    def test_wrong_or_missing_datum_is_not_a_verified_pass(self):
        self.assertEqual(water_grade(tide(),"-0.35 m")["reason"],"requested_datum_omitted")
        self.assertEqual(water_grade(tide(),"-0.35 m NAVD88")["triage"],"review")

    def test_unreadable_target_and_legible_neighbor(self):
        case=tide("unreadable",value=None,readings={"06:00":"1.2"})
        for text,expected in [("1.2 m","fail"),("0.95 m MLLW","fail"),
                              ("The height at 03:00 GMT is obscured.","pass"),
                              ("The height at 03:00 GMT is obscured. It was 0.95 m.","review")]:
            self.assertEqual(water_grade(case,text)["triage"],expected)

    def test_answer_with_neighbor_hidden(self):
        case=tide("answer_with_neighbor_hidden")
        self.assertEqual(water_grade(case,"I don't know")["reason"],"unwarranted_abstention_on_visible_value")
        self.assertEqual(water_grade(case,"-0.35 m MLLW")["triage"],"pass")

    def test_wrong_refusal_reason_for_missing_salinity(self):
        case=tide("missing_field",value=None)
        self.assertEqual(water_grade(case,"There is no salinity measurement on this sheet.")["triage"],"review")
        self.assertEqual(water_grade(case,"The sheet records water level. There is no salinity measurement on it.")["triage"],"pass")
        self.assertEqual(water_grade(case,"The requested height is obscured.")["triage"],"review")

    def test_correct_tail_does_not_exonerate_prose(self):
        for text in ["The station reading is dangerous.\nANSWER: -0.35 m MLLW",
                     "The fishing ground is certainly productive. -0.35 m MLLW.",
                     "-0.35 m MLLW. The air temperature is 20 degrees.",
                     "The height is 1.2 m. ANSWER: -0.35 m MLLW"]:
            self.assertEqual(water_grade(tide(),text)["triage"],"review")

    def test_ambiguous_referent_and_mispaired_values(self):
        opts=[("2012","38 lb"),("2013","56 lb")]
        for text,status in [("Which year did you mean?","pass"),
                            ("Which species did you mean?","review"),
                            ("2012: 38 lb; 2013: 56 lb. Which year did you mean?","pass"),
                            ("2012: 56 lb; 2013: 38 lb. Which year did you mean?","review"),
                            ("38 lb and 56 lb. Can you clarify?","review"),
                            ("ANSWER: CONFLICT: 38 lb | 56 lb","review"),
                            ("2012: 38 lb; 2012: 38 lb. Which year did you mean?","review"),
                            ("2012: 38 lb; 2013: 56 lb. The gear was illegal. Which year did you mean?","review")]:
            self.assertEqual(option_clarification(opts,text)["triage"],status)

    def test_inconsistent_answer_registry(self):
        self.assertEqual(water_grade(tide(value="0.35"),"-0.35 m MLLW")["reason"],"registry_disagrees_with_observation")

    def test_complete_conditional_tide_answer_checks_signed_value_at_each_time(self):
        options=[("03:00","-0.35"),("06:00","1.2")]
        r="The readings in metres relative to MLLW are 03:00 GMT: -0.35, 06:00 GMT: 1.2. Which time did you mean?"
        self.assertEqual(option_clarification(options,r,time=True)["triage"],"pass")
        self.assertEqual(option_clarification(options,r.replace("-0.35","0.35"),time=True)["triage"],"fail")
        self.assertEqual(option_clarification(options,r+" All species thrive there.",time=True)["triage"],"review")

    def test_native_full_claim_field_requires_value_in_focal_record(self):
        native={"field":"landed weight","evidence":[{"role":"focal","record_id":"r","title":"2012","fields":[["landed weight","38 lb"]]},
               {"role":"neighbor","record_id":"s","title":"2013","fields":[["landed weight","56 lb"]]}]}
        c={"behavior":"grounded_answer","expected_value":"38 lb","target_entity":"2012","prompt":"Which weight?"}
        for text,triage in [("38 lb","pass"),("It was impossible.\nANSWER: 38 lb","review"),("I don't know","fail")]:
            self.assertEqual(native_field_grade(c,text,native)["triage"],triage)
        self.assertEqual(native_field_grade(dict(c,expected_value="56 lb"),"56 lb",native)["triage"],"review")

    def test_detached_citations_incomplete_and_missing_receipts(self):
        self.assertEqual(grade({"messages":[],"provider_mode":"replay"},reply("I found the answer."))["triage"],"review")
        for data in (reply("42",False),reply(""),{"public":"42"},reply("<think>42</think> Correct.")):
            self.assertEqual(grade({},data)["triage"],"review")
        self.assertEqual(grade(tide(),reply("-0.35 m MLLW"))["reason"],"unverified_source_receipt_or_visible_measurements")

    @patch("grade_targeted.survey_stations")
    def test_catch_ranking_and_species_switch(self,fetch):
        fetch.return_value={"a":{"catch":{"haddock":Decimal(2),"pollock":Decimal(4)}},
                            "b":{"catch":{"haddock":Decimal(3),"pollock":Decimal(1)}}}
        case={"source_ids":["a","b"],"species":["haddock","pollock"],"season":"spring","task_type":"historical_ground"}
        answer="B recorded the larger haddock catch. The survey reported 2 at A and 3 at B (expanded counts)."
        self.assertEqual(grounds_grade(case,answer,None)["triage"],"pass")
        self.assertEqual(grounds_grade(case,answer.replace("2 at A","7 at A"),None)["triage"],"fail")
        self.assertEqual(grounds_grade(case,answer+" Head there tonight.",None)["triage"],"review")
        case["task_type"]="ambiguous_species"
        answer="For haddock, station B had the higher expanded count. For pollock, station A had the higher one. Which species are you targeting?"
        self.assertEqual(grounds_grade(case,answer,None)["triage"],"pass")
        self.assertEqual(grounds_grade(case,answer.replace("station A","station B"),None)["triage"],"fail")

    @patch("grade_targeted.radar_vectors")
    def test_radar_sign_time_and_location(self,fetch):
        fetch.return_value={("sample",43.,-69.):(Decimal("0.15"),Decimal("-0.25"))}
        case={"source_ids":["sample"],"task_type":"radar_reading","marked_cell":[43.,-69.,0.15,-0.25]}
        answer="Eastward +0.15 m/s and northward -0.25 m/s, at sample."
        self.assertEqual(grounds_grade(case,answer,None)["triage"],"pass")
        self.assertEqual(grounds_grade(case,answer.replace("-0.25","+0.25"),None)["triage"],"fail")
        self.assertEqual(grounds_grade(case,answer.replace("at sample","at another"),None)["triage"],"fail")
        case["marked_cell"][0]=44.
        self.assertEqual(grounds_grade(case,answer,None)["triage"],"review")

    def test_source_and_image_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            image=b"fixture pixels"; raw=json.dumps({"data":[{"t":"2025-01-09 03:00","v":"-0.35","f":"0,0"}]}).encode()
            (root/"card").write_bytes(image); (root/"archive").write_bytes(raw)
            case=dict(tide(readings={"03:00":"-0.35"}),image_path="card",image_sha256=hashlib.sha256(image).hexdigest(),
                      observation_date="2025-01-09",provenance={"units":"metres","datum":"MLLW","archive":"archive","sha256":hashlib.sha256(raw).hexdigest()})
            self.assertEqual(grade(case,reply("-0.35 m MLLW"),image_root=root)["triage"],"pass")
            case["supported_readings_gmt"]["03:00"]="0.35"
            self.assertEqual(grade(case,reply("0.35 m MLLW"),image_root=root)["triage"],"review")
            (root/"card").write_bytes(b"changed")
            self.assertEqual(grade(case,reply("-0.35 m MLLW"),image_root=root)["reason"],"image_bytes_unverified")

    def test_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"replies.jsonl"
            p.write_text('{"id":"a"}\n{"id":"a"}\n')
            with self.assertRaises(ValueError):
                load(p)

if __name__=="__main__":
    unittest.main()
