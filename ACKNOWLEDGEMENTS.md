# Acknowledgements and licensing notes

signalforge is an **original codebase** released under the MIT License. It does not contain
code, text, data or assets copied from the projects below. They are listed because they shaped
the ideas and because you may want to use them alongside this project.

## Machine Learning for Trading (Stefan Jansen)

<https://github.com/stefan-jansen/machine-learning-for-trading>

The workflow in signalforge (labels, features, purged walk-forward validation, gradient
boosting, cost-aware backtests, and multiple-testing control with the Deflated Sharpe Ratio)
follows methodology that the book and its companion repository teach. All implementations here
were written from scratch against the published methods.

* The repository's **code** is MIT-licensed. Its **book content** is all rights reserved, and
  one dataset file in it is © AlgoSeek and is *not* covered by the MIT license. Read its license
  and data attribution before reusing anything from it.
* Please buy the book and work through the notebooks. They go far deeper than this project.

## Fincept Terminal (Fincept Corporation)

<https://github.com/Fincept-Corporation/FinceptTerminal>

signalforge can write plain CSV/JSON files (signals, watchlists, weights) that you can load
into desktop analysis tools such as Fincept Terminal. It does not bundle, link against, or
copy any Fincept code.

* The open edition of Fincept Terminal is licensed **AGPL-3.0-or-later**, and "Fincept",
  "Fincept Terminal" and the Fincept logo are trademarks of Fincept Corporation. Copying its
  code into this repository would make the combined work AGPL-3.0 and would not permit
  rebranding, which is why this project keeps the two separate.
* signalforge is not affiliated with, endorsed by, or sponsored by Fincept Corporation or
  Stefan Jansen.

## Methods

* M. López de Prado, *Advances in Financial Machine Learning* (2018): triple-barrier
  labelling, purging and embargo.
* D. Bailey and M. López de Prado, "The Deflated Sharpe Ratio" (2014), and "The Sharpe Ratio
  Efficient Frontier" (2012).
