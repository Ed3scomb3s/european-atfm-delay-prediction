**European Airport Next-Day Delay Prediction via Layered Multi-Source Modelling**

# **1\. Team and Roles**

| Student | Planned Contribution |
| :---- | :---- |
| **Etienne Descombes** | Lead developer and modeller. Build the full Python pipeline, train LightGBM/ridge/baseline across L1, L2, L3 configs, run cross-validation and SHAP analysis. Refined the project scope. |
| **Nia Sekania** | Project ideation and presentation lead. Originated the layered prediction idea. Design and deliver the group presentation, write discussion and conclusion sections. |
| **Vladimir Nekhviadovitch** | Network data engineer (L3). Process OPDI flight-list data into an airport graph, compute upstream exposure, centrality, and community features. Aviation industry background. |
| **Georges-William Nkamla Nziki** | Delay data pipeline (L1). Ingest and clean EUROCONTROL ATFM delay data, build lagged and rolling features, deliver the L1 feature table. Aviation industry background. |
| **Hugo Suarez Benjumeda** | Weather data engineer and evaluation analyst (L2). Build the weather feature table from Meteostat/ERA5, run stratified performance analyses by airport, season, and severity. |
| **Antoni Heresi Martinez** | Literature review, report writing, and coordination. Research and synthesize academic sources, write the introduction, lit review, and methods sections, manage APA 7 referencing. |
| **Jesus Sanchez Murga** | Data collection, QA, and documentation. Download all raw datasets, run completeness checks, maintain the data dictionary, format tables and figures, proofread the final report. |

All members contribute to the final report and presentation. Roles will overlap in practice, especially during the integration and writing phases.

# **2\. Introduction**

Flight delays are a major operational issue for European aviation. They affect passenger journeys, add to fuel burn from holding and rerouting, and impact the ability of airlines to schedule staff and book seats. The situation has been deteriorating. Average en-route ATFM delay per flight reached 2.13 minutes in 2024, the highest level for decades (EUROCONTROL Performance Review Commission, 2025). The 2023 all-causes delay annual report put the average delay per flight at 17.6 minutes, with ATC staffing and capacity issues accounting for 84.5% of controllable delays (EUROCONTROL CODA, 2024).

A major challenge, though, is that delays propagate. If a hub airport is delayed, the knock-on effect on connecting flights can spread to airports that have perfect weather and no problems of their own. To forecast delays at a specific airport, you must consider other airports, too. This is why, in our project, we forecast next-day arrival ATFM delay risk for the top 30 to 50 European airports, incorporating weather and network information on top of a base model of historical delay risk.

We designed the project around three research questions:

1. Can a gradient-boosting model predict next-day arrival ATFM delay minutes at an airport with meaningful accuracy, defined as MAE below the naive baseline and R-squared above 0.3?  
2. How much does adding meteorological features improve over a pure delay-history baseline?  
3. Does including weighted upstream delays further reduce prediction error, and for which airports is this effect strongest?

As a secondary, exploratory question: Which airports are most sensitive to upstream disruptions, and which act as leading indicators for their region? This is a descriptive question addressed through SHAP analysis and network visualization rather than prediction.

The unit of analysis is the airport-day. We train on 2022-2024 data with time-series cross-validation and hold out 2025 as a strict temporal test set. The primary target is daily total arrival ATFM delay minutes per airport, with a secondary binary flag for high-delay days (above the 75th percentile).

The stakeholders are airline operations control centres, airport operations teams, and EUROCONTROL network managers. A next-day forecast issued in the evening could directly inform the next morning's staffing levels, gate assignments and ground handling capacity, providing the operations teams with advance notice before the disruption hits.

# **3\. Literature Review**

In Europe, there are different difficulties. The United States is covered by a single air navigation service provider (FAA), whereas in Europe there are over 30 national air navigation service providers. During busy periods, this can cause coordination issues. According to the 2023 CODA report from EUROCONTROL, en-route ATFM delays increased by 82.7% from 2015, despite an increase of only 11.5% in traffic (EUROCONTROL CODA, 2024). The 2024 Performance Review Report from EUROCONTROL also concludes that structural capacity issues remain and that these issues vary widely across the network (EUROCONTROL Performance Review Commission, 2025). This is why predictive delay analytics is particularly useful in Europe; the problems are structural, meaning it will be challenging to resolve them solely through infrastructure.

Numerous studies on flight delay prediction using machine learning have been conducted for more than 10 years. The existing literature demonstrates that tree-based ensemble learning methods are the most suitable for tabular multi-features data. To the best of our knowledge, one of the earliest works on predicting aggregate airport delays using Random Forests was conducted by Rebollo and Balakrishnan (2014). They considered both local and upstream delay information as features in their models. The results indicated that including network-aware features can enhance the accuracy of delay predictions. This insight is what inspired us to design a two-layer framework. Kim et al. (2016) applied deep neural networks to predict flight delays with large-scale US flight data, which showed better performance than shallow models. However, their model requires more data and computational resources compared to tree-based ensemble models. Another study, Dai (2024) conducted a comparison of XGBoost, LightGBM and CatBoost on flight-level delay classification. The results suggested that these three models perform comparably well, which further confirmed that a gradient boosting model is a good choice for delay-related predictions. We select LightGBM in particular for several reasons. Firstly, LightGBM adopts Gradient-based One-Side Sampling and Exclusive Feature Bundling for handling large-scale data (Ke et al., 2017). Secondly, LightGBM has built-in support for categorical variables, such as origin/destination airport codes in our case. Finally, LightGBM can be perfectly integrated with SHAP, another package we will use for interpreting the importance of features. We believe these factors are essential for a student project with limited computing resources that require interpretable results.

Weather is a key driver of delays. In this paper, Choi et al. (2016) applied random forests and Adaboost to 10 years of US flight and weather data, and the results are that visibility, wind speed and precipitation are the most predictive weather features. This suggests that when building the Layer 2, we can focus on these variables rather than using all weather features. Indeed, our features, which are composed of daily wind, precipitation, temperature and pressure are driven by this result.

This contagion effect is also observed in the airport network. Fleurquin et al. (2013) developed an agent-based model to simulate the contagion effect of delay from the perspective of both aircraft rotation and passenger connection, and pointed out that the contagion effect is more serious when the propagation goes through the hub airports. Du et al. (2018) identified the directional causality of airport delay propagation with the use of Granger causality test, and demonstrated that a large airport can accept the propagated delays from multiple airports, but may not necessarily spread the delays to other airports. Zanin and Lillo (2013) laid the theoretical foundation for complex network modeling of airports, and argued that the complex network of airports presents scale-free and hub-and-spoke topological characteristics.

The propagation patterns above have been incorporated in recent works using graph neural networks. In Zeng et al. (2021), the authors employed graph convolution and LSTM for 325 US airports. In Zheng et al. (2024), the authors proposed a multi-attention mechanism to learn the different types of relationships between airports. In Li et al. (2025), the authors surveyed the literature and pointed out that network propagation and machine learning prediction is the most promising direction. However, graph-based deep learning models are not interpretable and require large amounts of engineering. In this project, we take a more interpretable approach: we calculate interpretable network features (e.g., upstream exposure, centrality, community structure) and use them to train an interpretable LightGBM model with SHAP values (Lundberg & Lee, 2017). The authors in Xie et al. (2021) argued that this type of interpretability is more and more necessary for the adoption in practice in the air traffic management, since decisions are involved in both safety and efficiency.

The majority of these studies is related to the US National Airspace System. There is a lack of studies using the described techniques for European airports. The delay propagation mechanisms are different in Europe because of the non-optimal structure of the European airspace and the type of ATFM regulations applied on en-route level. Using the layered approach we are able to systematically investigate the added value of weather and network information for European airport delay predictions.

# **4\. Methods**

## **4.1 Layered Feature Design**

We organize our model in three layers that incorporate an additional data source at a time. We were motivated to do so by the finding in Rebollo and Balakrishnan (2014) that sequentially including sets of features uncovers their individual contributions to the predictive power.

| Layer | Features Added | Dataset Used |
| :---- | :---- | :---- |
| L1 \- Baseline | Lagged delays (t-1, t-2, t-7), rolling 7/28-day mean and std, daily arrival/departure counts, day of week, month, holiday flags | EUROCONTROL ANS Performance |
| L2 \- Weather | Daily max wind speed and gust, total precipitation (mm), mean temperature, sea-level pressure, visibility proxy | ERA5 / Meteostat |
| L3 \- Network | Upstream delay exposure (traffic-weighted mean of origin delays at t-1), downstream exposure, weighted in-degree, PageRank, Louvain community label | OPDI flight list |

Unless otherwise noted, all rolling statistics and lagged features are constructed on historical data up to the time of prediction. The weather data is also associated with each airport by nearest station (for station data) or grid cell (for grid data). We also construct a directed weighted graph for each month on the OPDI data, where the nodes are airports, and the edges are weighted by the number of flights between them.

## **4.2 Data Sources**

Delay labels come from the EUROCONTROL ANS Performance airport arrival ATFM delay dataset (publicly available, daily aggregation). Weather comes from the Meteostat Python library (dev.meteostat.net) with ERA5 reanalysis as fallback. Network features come from OPDI monthly flight-list Parquet files (publicly downloadable from opdi.aero). All three sources have been confirmed as accessible.

## **4.3 Modelling Plan**

We train a single global model across all airports, using airport codes as a categorical feature so the model can learn airport-specific patterns while benefiting from shared structure. We compare three models. The naive baseline predicts tomorrow's delay as the rolling 7-day mean. Ridge regression provides a linear reference point. LightGBM is the primary model because gradient boosting consistently outperforms linear and deep learning methods on structured tabular data (Dai, 2024), and its speed allows rapid experimentation across configurations (Ke et al., 2017). Each ML model is trained in three configurations (L1, L1+L2, L1+L2+L3) with 5-fold expanding-window time-series cross-validation.

## **4.4 Hypotheses and Expected Outcomes**

Based on the literature, we expect:

* L1 (history only) will capture a large share of delay variation, since airport delays are strongly autocorrelated and seasonal.  
* L2 (adding weather) will improve MAE by roughly 10-20% over L1, especially during winter when weather disruptions peak. This estimate draws on the effect sizes reported by Choi et al. (2016).  
* L3 (adding network exposure) will improve predictions mainly for hub airports that receive traffic from many origins. For smaller airports with few connections, the network signal may be weak.  
* A null result for L3 is still valuable. It would tell us that local history and weather are sufficient for next-day European delay prediction.

## **4.5 Evaluation Plan**

The training window is 2022-2024. The test window is 2025 and is unseen during training or hyperparameter tuning. We will report the following metrics for regression: MAE, RMSE, R-squared. For the classification sub-problem we will report: AUC-ROC, F1, and calibration curve. We will perform stratified analysis to evaluate performance across different types of airports, seasons and magnitudes of delay (top 5% worst days vs rest). We will use SHAP values for global and airport-specific feature attribution. We will choose 2-3 significant impact weeks as case studies to illustrate the activation of network variables.

## **4.6 Feasibility and Risk Management**

Stacking: Our biggest de-risking feature. In the event that the OPDI data takes a while to be released or the network is poor, we still have the L1+L2 combined solution. For the weather station gaps, we still have the closest station solution and the \>80% airports filter. For the computational load, the scope can be narrowed to 30-50 airports and the OPDI can be aggregated monthly. Finally, all data is public and is already validated.

# **References**

Choi, S., Kim, Y. J., Briceno, S., & Mavris, D. (2016). Prediction of weather-induced airline delays based on machine learning algorithms. In *2016 IEEE/AIAA 35th Digital Avionics Systems Conference (DASC)* (pp. 1-6). IEEE.

Dai, M. (2024). A hybrid machine learning-based model for predicting flight delay through aviation big data. *Scientific Reports*, *14*, 4603\.

Dalmau, R. (2024). Probabilistic and explainable tree-based models for rotational reactionary flight delay prediction. *CEAS Aeronautical Journal*, *15*(4), 1157-1173. https://doi.org/10.1007/s13272-024-00750-w

Du, W.-B., Zhang, M.-Y., Zhang, Y., Cao, X.-B., & Zhang, J. (2018). Delay causality network in air transport systems. *Transportation Research Part E: Logistics and Transportation Review*, *118*, 466-476.

EUROCONTROL Central Office for Delay Analysis (CODA). (2024). *All-causes delays to air transport in Europe: Annual 2023*. EUROCONTROL.

EUROCONTROL Performance Review Commission. (2025). *Performance Review Report (PRR) 2024*. EUROCONTROL.

Fleurquin, P., Ramasco, J. J., & Eguiluz, V. M. (2013). Systemic delay propagation in the US airport network. *Scientific Reports*, *3*, 1159\.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3149-3157).

Kim, Y. J., Choi, S., Briceno, S., & Mavris, D. (2016). A deep learning approach to flight delay prediction. In *2016 IEEE/AIAA 35th Digital Avionics Systems Conference (DASC)* (pp. 1-6). IEEE.

Li, X., Wang, Y., & Zhang, H. (2025). A review of research on flight delay propagation: Current situation and prospect. *Journal of Advanced Transportation*, *2025*, 4851103\.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765-4774).

Mas-Pujol, S., & Delgado, L. (2024). Prediction of ATFM impact for individual flights: A machine learning approach. *Expert Systems with Applications*, *252*, 124146\. https://doi.org/10.1016/j.eswa.2024.124146

McCarthy, N., Karzand, M., & Lecue, F. (2019). Amsterdam to Dublin eventually delayed? LSTM and transfer learning for predicting delays of low cost airlines. *Proceedings of the AAAI Conference on Artificial Intelligence*, *33*(01), 9541-9546. https://doi.org/10.1609/aaai.v33i01.33019541

Rebollo, J. J., & Balakrishnan, H. (2014). Characterization and prediction of air traffic delays. *Transportation Research Part C: Emerging Technologies*, *44*, 231-241.

Xie, Y., Pongsakornsathien, N., Gardi, A., & Sabatini, R. (2021). Explanation of machine-learning solutions in air-traffic management. *Aerospace*, *8*(8), 224\.

Zanin, M., & Lillo, F. (2013). Modelling the air transport with complex networks: A short review. *The European Physical Journal Special Topics*, *215*(1), 5-21.

Zeng, W., Li, J., Quan, Z., & Lu, X. (2021). A deep graph-embedded LSTM neural network approach for airport delay prediction. *Journal of Advanced Transportation*, *2021*, 6638130\.

Zheng, H., Wang, Z., Zheng, C., Wang, Y., Fan, X., Cong, W., & Hu, M. (2024). A graph multi-attention network for predicting airport delays. *Transportation Research Part E: Logistics and Transportation Review*, *181*, 103375\.