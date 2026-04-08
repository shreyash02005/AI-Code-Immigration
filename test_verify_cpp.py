from migration_engine.verification_agent import run_verification_agent, build_llm, Language

legacy_code = """
class DataProcessor {
public:
    int* data;
    int size;
    DataProcessor(int s) { size = s; data = new int[s]; }
// This will cause a memory leak every time a DataProcessor is destroyed.
};

int main() {
    return 0;
}
"""

modernised_code = legacy_code
llm = build_llm()

# Running it as a proper CPP file
try:
    report = run_verification_agent(
        "OrderService.cpp", legacy_code, modernised_code, llm
    )
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
