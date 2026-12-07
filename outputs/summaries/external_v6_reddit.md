| config   | view   | label   | model              | family   | type   |   n_input |   사진같음% |   진짜같음% |   n_view |   AI% |   보류% |   실제% |   P중앙값 |   AUC(vs real) |
|:---------|:-------|:--------|:-------------------|:---------|:-------|----------:|------------:|------------:|---------:|------:|--------:|--------:|----------:|---------------:|
| reddit   | crop   | fake    | reddit             | unseen   | image  |       400 |           0 |           0 |        4 |  75   |     0   |    25   |     0.908 |          0.875 |
| reddit   | crop   | fake    | reddit             | unseen   | video  |       400 |           0 |           0 |       50 |  26   |     2   |    72   |     0.202 |          0.867 |
| reddit   | crop   | real    | reddit             | real     | image  |       400 |         nan |         nan |       48 |   0   |     6.2 |    93.8 |     0.026 |        nan     |
| reddit   | crop   | real    | reddit             | real     | video  |       400 |         nan |         nan |       17 |   0   |     5.9 |    94.1 |     0.037 |        nan     |
| reddit   | crop   | fake    | [합계:전체:all]    | all      | nan    |       nan |         nan |         nan |       54 |  29.6 |     1.9 |    68.5 |     0.212 |          0.867 |
| reddit   | crop   | fake    | [합계:전체:unseen] | unseen   | nan    |       nan |         nan |         nan |       54 |  29.6 |     1.9 |    68.5 |     0.212 |          0.867 |
| reddit   | full   | fake    | reddit             | unseen   | image  |       400 |           0 |           0 |        8 |  87.5 |     0   |    12.5 |     0.987 |          0.989 |
| reddit   | full   | fake    | reddit             | unseen   | video  |       400 |           0 |           0 |       79 |  38   |    11.4 |    50.6 |     0.469 |          0.946 |
| reddit   | full   | real    | reddit             | real     | image  |       400 |         nan |         nan |       48 |   4.2 |     0   |    95.8 |     0.004 |        nan     |
| reddit   | full   | real    | reddit             | real     | video  |       400 |         nan |         nan |       20 |   0   |     0   |   100   |     0.003 |        nan     |
| reddit   | full   | fake    | [합계:전체:all]    | all      | nan    |       nan |         nan |         nan |       87 |  42.5 |    10.3 |    47.1 |     0.593 |          0.95  |
| reddit   | full   | fake    | [합계:전체:unseen] | unseen   | nan    |       nan |         nan |         nan |       87 |  42.5 |    10.3 |    47.1 |     0.593 |          0.95  |