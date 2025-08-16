import argparse
from crew.flow import run_pipeline
from crewai import Crew

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", required=True, help="User question / request")
    args = ap.parse_args()
    out = run_pipeline(args.ask)
    print("\n=== INTENT ===\n", out["intent"])
    print("\n=== SUMMARY ===\n", out["summary"])
    print("\n=== RESULT ===\n", out["result"])
    if isinstance(out["result"], dict) and out["result"].get("save_path"):
        print("\nFiles written to:", out["result"]["save_path"])

crew = Crew.from_yaml('crew.yaml')
crew.kickoff()
