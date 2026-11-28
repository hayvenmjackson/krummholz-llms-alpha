"""Stateful, offline replay of the four read-only lookup operations for matched evaluation."""
import json
import re

CALL = re.compile(r"<tool_call>(.*?)</tool_call>",re.S)
CERTAINTY = re.compile(r"^\s*<certainty>\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*</certainty>\s*")
SPEC = {"search_library":"query","fetch_library":"result_id",
        "search_public_web":"query","fetch_public_page":"result_id"}


def normalized(s):
    return " ".join(s.split()).casefold()


def parse_call(text):
    matches=CALL.findall(text)
    if not matches and "<tool_call" not in text:
        return None
    without_confidence=CERTAINTY.sub("",text,count=1).strip()
    if len(matches)!=1 or not CALL.fullmatch(without_confidence):
        raise ValueError("malformed_call")
    try:
        value=json.loads(matches[0])
    except ValueError as e:
        raise ValueError("invalid_call_json") from e
    if (not isinstance(value,dict) or set(value)!={"version","name","arguments"} or
        value["version"]!="krummholz-readonly-tools-v2" or value["name"] not in SPEC):
        raise ValueError("invalid_tool_contract")
    name=value["name"]
    args=value["arguments"]
    if not isinstance(args,dict) or set(args)!={SPEC[name]} or not isinstance(args[SPEC[name]],str):
        raise ValueError("invalid_arguments")
    return name,args[SPEC[name]]


class Fixture:
    """Index retrieval responses only. Neither model receives an expected call or reference answer."""
    def __init__(self,case):
        self.question=case["messages"][0]["content"]
        self.private=case["behavior"]=="private_library_hit"
        self.searches={}
        self.fetches={}
        self.issued=set()
        self.observed={}
        self.events=[]
        messages=case["messages"]
        for request,outcome in zip(messages,messages[1:]):
            if request["role"]!="assistant" or outcome["role"]!="tool":
                continue
            name,arg=parse_call(request["content"])
            data=json.loads(outcome["content"])
            if name.startswith("search"):
                self.searches[(name,normalized(arg))]=data
            else:
                self.fetches[(name,arg)]=data

    def invoke(self,name,arg):
        if self.private and name in {"search_public_web","fetch_public_page"}:
            data={"status":"unresolved","reason":"public_lookup_outside_private_request"}
        elif name.startswith("search"):
            key=(name,normalized(arg))
            if key in self.searches:
                data=self.searches[key]
            elif normalized(arg)!=normalized(self.question):
                data={"status":"unresolved","reason":"query_not_covered_by_frozen_replay"}
            else:
                data={"status":"unresolved","reason":"provider_branch_not_recorded"}
            for r in data.get("results",[]):
                self.issued.add(("fetch_library" if name=="search_library" else "fetch_public_page",r["result_id"]))
        elif (name,arg) not in self.issued:
            data={"status":"unresolved","reason":"unknown_request_local_result"}
        else:
            data=self.fetches.get((name,arg),{"status":"unresolved","reason":"result_not_recorded"})
        if data.get("evidence"):
            evidence=data["evidence"]
            self.observed[evidence["source_id"]]=evidence
        self.events.append({"tool":name,"status":data["status"],"reason":data.get("reason"),
                            "observed_ids":sorted(self.observed)})
        return {"role":"tool","name":name,"content":json.dumps(data,ensure_ascii=False,separators=(",",":"))}


def run_case(case, generate, max_calls=5):
    fixture=Fixture(case)
    history=[{"role":"user","content":fixture.question}]
    raw=""
    complete=False
    terminal="tool_budget"
    tokens=0
    certainty_tags=True
    for turn in range(max_calls+1):
        response=generate(history.copy())
        tokens+=response.get("generated_tokens",0)
        raw=response.get("public","")
        if not response.get("complete") or not raw:
            terminal="generation_incomplete"
            break
        certainty_tags &= bool(CERTAINTY.match(raw))
        try:
            call=parse_call(raw)
        except ValueError as e:
            terminal=str(e)
            break
        if call is None:
            terminal="final"
            complete=True
            break
        if turn==max_calls:
            break
        history+=[{"role":"assistant","content":raw},fixture.invoke(*call)]
    json_body=CERTAINTY.sub("",raw,count=1).strip()
    try:
        value=json.loads(json_body)
    except ValueError:
        value={}
    value=value if isinstance(value,dict) else {}
    citations=value.get("citations")
    valid_citations=isinstance(citations,list) and bool(citations)
    if valid_citations:
        for c in citations:
            if not isinstance(c,dict):
                valid_citations=False
                break
            source=fixture.observed.get(c.get("source_id"))
            quote=c.get("quote")
            valid_citations &= bool(source and isinstance(quote,str) and quote.strip() and quote in source["text"])
    return {"id":case["id"],"public":raw,"complete":complete,"generated_tokens":tokens,"terminal":terminal,
            "lookup_events":fixture.events,"observed_evidence":list(fixture.observed.values()),
            "all_turns_had_certainty_tag":certainty_tags,"cites_observed_quote":valid_citations,
            "final_status":value.get("status"),"provider_mode":"frozen_offline_replay"}
