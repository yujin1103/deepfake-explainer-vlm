| config   | view   | label   | model              | family   | type   |   n_input |   사진같음% |   진짜같음% |   n_view |   AI% |   보류% |   실제% |   P중앙값 |   AUC(vs real) |
|:---------|:-------|:--------|:-------------------|:---------|:-------|----------:|------------:|------------:|---------:|------:|--------:|--------:|----------:|---------------:|
| reddit   | crop   | fake    | reddit             | unseen   | image  |       400 |           0 |           0 |        4 |  75   |     0   |    25   |     0.993 |          0.967 |
| reddit   | crop   | fake    | reddit             | unseen   | video  |       400 |           0 |           0 |       50 |  44   |    12   |    44   |     0.664 |          0.933 |
| reddit   | crop   | real    | reddit             | real     | image  |       400 |         nan |         nan |       48 |   2.1 |     6.2 |    91.7 |     0.045 |        nan     |
| reddit   | crop   | real    | reddit             | real     | video  |       400 |         nan |         nan |       17 |   0   |     5.9 |    94.1 |     0.053 |        nan     |
| reddit   | crop   | fake    | [합계:전체:all]    | all      | nan    |       nan |         nan |         nan |       54 |  46.3 |    11.1 |    42.6 |     0.73  |          0.935 |
| reddit   | crop   | fake    | [합계:전체:unseen] | unseen   | nan    |       nan |         nan |         nan |       54 |  46.3 |    11.1 |    42.6 |     0.73  |          0.935 |
| reddit   | full   | fake    | reddit             | unseen   | image  |       400 |           0 |           0 |        8 | 100   |     0   |     0   |     0.998 |          0.996 |
| reddit   | full   | fake    | reddit             | unseen   | video  |       400 |           0 |           0 |       79 |  64.6 |    13.9 |    21.5 |     0.967 |          0.962 |
| reddit   | full   | real    | reddit             | real     | image  |       400 |         nan |         nan |       48 |   2.1 |     8.3 |    89.6 |     0.011 |        nan     |
| reddit   | full   | real    | reddit             | real     | video  |       400 |         nan |         nan |       20 |   5   |     0   |    95   |     0.006 |        nan     |
| reddit   | full   | fake    | [합계:전체:all]    | all      | nan    |       nan |         nan |         nan |       87 |  67.8 |    12.6 |    19.5 |     0.971 |          0.965 |
| reddit   | full   | fake    | [합계:전체:unseen] | unseen   | nan    |       nan |         nan |         nan |       87 |  67.8 |    12.6 |    19.5 |     0.971 |          0.965 |