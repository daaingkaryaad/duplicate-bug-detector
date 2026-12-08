from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from app.search_engine import CANDIDATE_K, SearchEngine


# Fictional reports with local identifiers.
REPORTS = (
    (101, "workbench", "editor", "2.4", "Editor freezes when opening a large workspace after restart"),
    (102, "workbench", "editor", "2.3", "Editor becomes unresponsive while restoring tabs on startup"),
    (103, "workbench", "workspace", "2.4", "Large workspace takes several minutes to index after import"),
    (104, "workbench", "editor", "2.4", "Editor loses unsaved changes when switching workspaces"),
    (105, "workbench", "workspace", "2.4", "Workspace restore stalls when a project references a missing folder"),
    (106, "workbench", "editor", "2.4", "Opening a large log file freezes the editor"),
    (107, "workbench", "debugger", "2.4", "Breakpoint disappears when opening a linked source file"),
    (108, "build tools", "compiler", "1.9", "Build fails when the output path contains spaces"),
    (109, "build tools", "compiler", "1.8", "Incremental build skips a source file after rename"),
    (110, "workbench", "editor", "2.4", "Tab close button is invisible in high contrast mode"),
    (111, "workbench", "workspace", "2.4", "Workspace startup freezes while restoring unopened editor tabs"),
    (112, "build tools", "dependencies", "1.9", "Dependency refresh keeps retrying after the network reconnects"),
)


class DemoSearchEngine(SearchEngine):
    score_label = "Text similarity"

    def __init__(self):
        self.bugs = [
            {"id": bug_id, "product": product, "component": component, "version": version,
             "short_desc": summary}
            for bug_id, product, component, version, summary in REPORTS
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.vectors = self.vectorizer.fit_transform([bug["short_desc"] for bug in self.bugs])

    def _retrieve(self, query_text):
        query = self.vectorizer.transform([query_text])
        scores = linear_kernel(query, self.vectors)[0]
        ranked = (-scores).argsort(kind="stable")[:CANDIDATE_K]
        return [(self.bugs[index], float(scores[index])) for index in ranked if scores[index] > 0]
