from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from typing import Any, Dict

from analyzer import analyze_report


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="Arovia Medical Report Analyzer API",
    description="API for analyzing medical reports from backend JSON.",
    version="1.0.0"
)


# ============================================================
# REQUEST MODEL
# ============================================================

class MedicalReportRequest(BaseModel):

    report: Dict[str, Any]


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "service": "medical-report-analyzer"
    }


# ============================================================
# ANALYZE MEDICAL REPORT
# ============================================================

@app.post(
    "/analyze-report",
    response_class=PlainTextResponse
)
async def analyze_medical_report(
    request: MedicalReportRequest
):

    try:

        print("\n" + "=" * 80)
        print("NEW MEDICAL REPORT ANALYSIS")
        print("=" * 80)

        print("Received backend JSON.")

        # ----------------------------------------------------
        # GET REPORT JSON
        # ----------------------------------------------------

        report = request.report

        # ----------------------------------------------------
        # CHECK REPORT
        # ----------------------------------------------------

        if not report:

            raise HTTPException(
                status_code=400,
                detail="Medical report is empty."
            )

        # ----------------------------------------------------
        # SEND REPORT TO ANALYZER
        # ----------------------------------------------------

        print("Analyzing medical report...")

        summary = analyze_report(
            report
        )

        # ----------------------------------------------------
        # CHECK RESULT
        # ----------------------------------------------------

        if not summary:

            raise HTTPException(
                status_code=500,
                detail="Analyzer returned an empty response."
            )

        # ----------------------------------------------------
        # PRINT RESULT ON SERVER
        # ----------------------------------------------------

        print("\n")
        print("=" * 80)
        print("MEDICAL REPORT SUMMARY")
        print("=" * 80)
        print()

        print(summary)

        print()
        print("=" * 80)

        # ----------------------------------------------------
        # RETURN RESULT TO FRONTEND
        # ----------------------------------------------------

        return summary

    except HTTPException:

        raise

    except Exception as e:

        print("\nERROR:")
        print(str(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to analyze medical report."
        )