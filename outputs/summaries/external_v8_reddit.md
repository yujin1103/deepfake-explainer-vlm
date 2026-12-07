| config   | view   | label   | model              | family   | type   |   n_input |   사진같음% |   진짜같음% |   n_view |   AI% |   보류% |   실제% |   P중앙값 |   AUC(vs real) |
|:---------|:-------|:--------|:-------------------|:---------|:-------|----------:|------------:|------------:|---------:|------:|--------:|--------:|----------:|---------------:|
| reddit   | crop   | fake    | reddit             | unseen   | image  |       400 |           0 |           0 |        4 |  75   |     0   |    25   |     0.966 |          0.865 |
| reddit   | crop   | fake    | reddit             | unseen   | video  |       400 |           0 |           0 |       50 |  54   |    12   |    34   |     0.705 |          0.925 |
| reddit   | crop   | real    | reddit             | real     | image  |       400 |         nan |         nan |       48 |   4.2 |     4.2 |    91.7 |     0.068 |        nan     |
| reddit   | crop   | real    | reddit             | real     | video  |       400 |         nan |         nan |       17 |   5.9 |     0   |    94.1 |     0.095 |        nan     |
| reddit   | crop   | fake    | [합계:전체:all]    | all      | nan    |       nan |         nan |         nan |       54 |  55.6 |    11.1 |    33.3 |     0.731 |          0.921 |
| reddit   | crop   | fake    | [합계:전체:unseen] | unseen   | nan    |       nan |         nan |         nan |       54 |  55.6 |    11.1 |    33.3 |     0.731 |          0.921 |
| reddit   | full   | fake    | reddit             | unseen   | image  |       400 |           0 |           0 |        8 | 100   |     0   |     0   |     0.998 |          0.994 |
| reddit   | full   | fake    | reddit             | unseen   | video  |       400 |           0 |           0 |       79 |  69.6 |     3.8 |    26.6 |     0.977 |          0.966 |
| reddit   | full   | real    | reddit             | real     | image  |       400 |         nan |         nan |       48 |   2.1 |     0   |    97.9 |     0.02  |        nan     |
| reddit   | full   | real    | reddit             | real     | video  |       400 |         nan |         nan |       20 |   5   |     0   |    95   |     0.015 |        nan     |
| reddit   | full   | fake    | [합계:전체:all]    | all      | nan    |       nan |         nan |         nan |       87 |  72.4 |     3.4 |    24.1 |     0.986 |          0.968 |
| reddit   | full   | fake    | [합계:전체:unseen] | unseen   | nan    |       nan |         nan |         nan |       87 |  72.4 |     3.4 |    24.1 |     0.986 |          0.968 |