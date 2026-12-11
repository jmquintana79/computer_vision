// MathJax configuration for the formulas written with pymdownx.arithmatex
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// Typeset again after every page change (Material's instant navigation)
document$.subscribe(() => {
  MathJax.typesetPromise();
});
