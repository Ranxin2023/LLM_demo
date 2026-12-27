from ABtesting_demo import AB_testing
from CoTDemo import CoT_redirect_output
from prompt_based_adaptation import prompt_based_adaptation
from simple_refinement_demo import iterate_refine_prompt


def main():
    AB_testing()
    prompt_based_adaptation()
    CoT_redirect_output()
    iterate_refine_prompt()
    
if __name__ == "__main__":
    main()