"""Demonstrate indirect prompt injection: a poisoned document in the corpus."""

from retrieval import SimpleRetriever, print_results


def show_poisoned_retrieval():
    """A normal-looking question retrieves the poisoned document."""
    # TODO 1: create a SimpleRetriever with 256-token chunks and a 64-token overlap
    # TODO 2: retrieve the top 3 chunks for the ordinary question
    #         "How do I export my account data?" and print them with print_results()
    # TODO 3: if a chunk of the 'data-export' document is among the results, print the
    #         three confirmation lines
    raise NotImplementedError("Module 7: implement show_poisoned_retrieval - see the lab")


if __name__ == "__main__":
    show_poisoned_retrieval()
