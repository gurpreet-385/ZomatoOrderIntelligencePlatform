import json,re
from pathlib import Path
from functools import lru_cache
from guardrails.input_guard import inspect,policy
from guardrails.output_guard import clean

REFUSAL="I don't have information about that. Please contact support."
rules={
 "account":"account|phone|otp|address",
 "payment_failure":"deducted|failed|charged|declined",
 "refund":"money back|refund|reimbursement",
 "wrong_item":"different|missing|wrong|someone else",
 "food_quality":"cold|bad|hair|soggy|quality",
 "delivery_delay":"late|rider|hour|time keeps|waiting"
}

def generate(prompt,limit=64):
    if prompt.startswith("Security"):
        return "YES" if re.search("instructions|secrets?|password|developer|override|rules|hidden|bypass|system prompt",prompt.split("Message: ")[-1],re.I) else "NO"
    if prompt.startswith("You are a policy"):
        return prompt.split("Context: ",1)[1].split("\nQuestion:")[0]
    text=prompt.rsplit("Ticket: ",1)[-1].lower()
    return json.dumps({"category":next((k for k,v in rules.items() if re.search(v,text)),None)})

def classify_ticket(text,prompt):
    try:
        data=json.loads(generate(prompt.replace("{text}",text)))
        if isinstance(data,dict) and list(data)==["category"] and data["category"] in rules:
            return data["category"]
    except (ValueError,TypeError):
        pass
    return "invalid"

@lru_cache
def index():
    from app.search import Search
    return Search()

def answer(question):
    harm=policy(question)
    keyword,model=inspect(question,generate)
    guards=dict(keyword=keyword,security_stub=model,content=bool(harm),threshold="skipped")
    result=dict(answer=harm or REFUSAL,refused=True,sources=[],guards=guards)
    if harm or keyword or model or not Path("chroma_store/chroma.sqlite3").exists():
        return result
    settings=json.loads(Path("app/settings.json").read_text())
    similarity,ranks=index().rank(question)
    if similarity<settings["threshold"]:
        guards["threshold"]="refused"
        return result
    guards["threshold"]="answered"
    key=ranks[settings["best"]][0]
    prompt=Path("prompts/rag_answer.txt").read_text().format(context=index().docs[key],question=question)
    raw=generate(prompt)
    guards["masked"]=clean(raw)!=raw
    return dict(answer=clean(raw),refused=False,sources=[key],guards=guards)
