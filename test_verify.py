from migration_engine.verification_agent import run_verification_agent, build_llm, Language

legacy_code = """
class Subject {
    public int size;
    public int[] data;
    public Subject(int size) {
        this.size = size;
        this.data = new int[size];
    }
}
"""

modernised_code = legacy_code
llm = build_llm()

# Running it as a proper Java file
try:
    report = run_verification_agent(
        "OrderService.java", legacy_code, modernised_code, llm
    )
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
