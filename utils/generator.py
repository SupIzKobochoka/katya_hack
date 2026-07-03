import polars as pl


def generate_region_flags(df: pl.DataFrame) -> pl.DataFrame:
    col = "dp_address_unique_regions"
    prefix = "region_"

    return df.with_columns(
        [
            pl.col(col)
            .list.eval(pl.element().filter(pl.element() != "None"))
            .list.len()
            .fill_null(0)
            .cast(pl.Int16)
            .alias("dp_address_regions_total_cnt")
        ]
        + [
            pl.col(col)
            .list.contains(str(region))
            .fill_null(False)
            .cast(pl.Int8)
            .alias(f"{prefix}{region}_flag")
            for region in range(1, 100)
        ]
    )


def generate_features(df: pl.DataFrame, eps: float = 1e-6) -> pl.DataFrame:
    def div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
        return num / (den + pl.lit(eps))

    def hsum(names: list[str]) -> pl.Expr:
        return pl.sum_horizontal([pl.col(x).fill_null(0.0) for x in names])

    ratio_specs = [
        # 1) Денежные потоки: кредитовые/дебетовые обороты и динамика коротких окон к длинным.
        ("fe_cr_db_ratio_12m", "turn_cur_cr_sum_v2", "turn_cur_db_sum_v2"),
        ("fe_cr_db_ratio_3m", "avg_cur_cr_turn", "avg_cur_db_turn"),
        ("fe_cr_3m_to_12m", "avg_cur_cr_turn", "turn_cur_cr_avg_v2"),
        ("fe_db_3m_to_12m", "avg_cur_db_turn", "turn_cur_db_avg_v2"),
        ("fe_cr_7d_to_12m", "turn_cur_cr_7avg_avg_v2", "turn_cur_cr_avg_v2"),
        ("fe_db_7d_to_12m", "turn_cur_db_7avg_avg_v2", "turn_cur_db_avg_v2"),
        ("fe_all_cr_to_cur_cr_3m", "avg_credit_turn_rur", "avg_cur_cr_turn"),
        ("fe_all_db_to_cur_db_3m", "avg_debet_turn_rur", "avg_cur_db_turn"),
        ("fe_cur_cr_to_fdep_cr", "avg_cur_cr_turn", "avg_fdep_cr_turn"),
        ("fe_cur_db_to_fdep_db", "avg_cur_db_turn", "avg_fdep_db_turn"),
        # 2) Зарплата/выплаты: рост/падение выплат и согласованность источников дохода.
        (
            "fe_payout_3m_to_6m",
            "dp_payoutincomedata_payout_avg_3_month",
            "dp_payoutincomedata_payout_avg_6_month",
        ),
        (
            "fe_payout_3m_to_prev_year",
            "dp_payoutincomedata_payout_avg_3_month",
            "dp_payoutincomedata_payout_avg_prev_year",
        ),
        (
            "fe_payout_max_to_avg_3m",
            "dp_payoutincomedata_payout_max_3_month",
            "dp_payoutincomedata_payout_avg_3_month",
        ),
        (
            "fe_payout_max_to_avg_6m",
            "dp_payoutincomedata_payout_max_6_month",
            "dp_payoutincomedata_payout_avg_6_month",
        ),
        (
            "fe_payout_sum_to_avg_3m",
            "dp_payoutincomedata_payout_sum_3_month",
            "dp_payoutincomedata_payout_avg_3_month",
        ),
        ("fe_salary_1y_to_2y", "dp_ils_avg_salary_1y", "dp_ils_avg_salary_2y"),
        ("fe_salary_1y_to_3y", "dp_ils_avg_salary_1y", "dp_ils_avg_salary_3y"),
        ("fe_salary_2y_to_3y", "dp_ils_avg_salary_2y", "dp_ils_avg_salary_3y"),
        ("fe_dp_salary_to_bank_salary", "dp_ils_avg_salary_1y", "salary_6to12m_avg"),
        (
            "fe_payment_6m_to_12m",
            "dp_ils_paymentssum_avg_6m",
            "dp_ils_paymentssum_avg_12m",
        ),
        (
            "fe_payment_current_to_6m",
            "dp_ils_paymentssum_avg_6m_current",
            "dp_ils_paymentssum_avg_6m",
        ),
        (
            "fe_accpayment_3m_to_6m",
            "dp_ils_accpayment_avg_3m",
            "dp_ils_accpayment_avg_6m",
        ),
        (
            "fe_accpayment_6m_to_12m",
            "dp_ils_accpayment_avg_6m",
            "dp_ils_accpayment_avg_12m",
        ),
        (
            "fe_accpayment_current_to_6m",
            "dp_ils_accpayment_avg_6m_current",
            "dp_ils_accpayment_avg_6m",
        ),
        # 3) Стабильность оборотов: регулярность доходных/расходных потоков.
        ("fe_cr_max_to_avg", "turn_cur_cr_max_v2", "turn_cur_cr_avg_v2"),
        ("fe_cr_min_to_avg", "turn_cur_cr_min_v2", "turn_cur_cr_avg_v2"),
        ("fe_db_max_to_avg", "turn_cur_db_max_v2", "turn_cur_db_avg_v2"),
        ("fe_db_min_to_avg", "turn_cur_db_min_v2", "turn_cur_db_avg_v2"),
        # 4) Балансы/накопления: запас денег относительно оборотов, трат и прошлых значений.
        ("fe_total_balance_to_cr_turn", "total_rur_amt_cm_avg", "turn_cur_cr_avg_v2"),
        ("fe_curr_balance_to_cr_turn", "curr_rur_amt_cm_avg", "turn_cur_cr_avg_v2"),
        ("fe_dda_balance_to_cr_turn", "dda_rur_amt_curr_v2", "turn_cur_cr_avg_v2"),
        ("fe_curr_balance_3m_to_12m", "curr_rur_amt_3m_avg", "curr_rur_amt_cm_avg"),
        ("fe_dda_balance_3m_to_curr", "dda_rur_amt_3m_avg", "dda_rur_amt_curr_v2"),
        (
            "fe_balance_min_to_avg_1m",
            "min_balance_rur_amt_1m_af",
            "avg_balance_rur_amt_1m_af",
        ),
        (
            "fe_balance_max_to_avg_1m",
            "max_balance_rur_amt_1m_af",
            "avg_balance_rur_amt_1m_af",
        ),
        (
            "fe_curr_balance_change_rel",
            "curr_rur_amt_cm_avg_inc_v2",
            "curr_rur_amt_cm_avg_period_days_ago_v2",
        ),
        (
            "fe_total_balance_now_to_prev",
            "total_rur_amt_cm_avg",
            "total_rur_amt_cm_avg_period_days_ago_v2",
        ),
        ("fe_curr_balance_share", "curr_rur_amt_cm_avg", "total_rur_amt_cm_avg"),
        ("fe_dda_balance_share", "dda_rur_amt_curr_v2", "total_rur_amt_cm_avg"),
        ("fe_express_balance_share", "express_rur_amt_cm_avg", "total_rur_amt_cm_avg"),
        ("fe_loanacc_balance_share", "loanacc_rur_amt_cm_avg", "total_rur_amt_cm_avg"),
        # 5) Долговая нагрузка/кредитная емкость.
        ("fe_debt_to_cr_turn", "hdb_outstand_sum", "turn_cur_cr_avg_v2"),
        ("fe_debt_to_salary_1y", "hdb_outstand_sum", "dp_ils_avg_salary_1y"),
        ("fe_debt_to_balance", "hdb_outstand_sum", "total_rur_amt_cm_avg"),
        ("fe_relend_debt_to_cr_turn", "hdb_relend_outstand_sum", "turn_cur_cr_avg_v2"),
        ("fe_other_debt_to_total_debt", "hdb_other_outstand_sum", "hdb_outstand_sum"),
        ("fe_bki_limit_to_cr_turn", "hdb_bki_total_max_limit", "turn_cur_cr_avg_v2"),
        (
            "fe_bki_limit_to_salary_1y",
            "hdb_bki_total_max_limit",
            "dp_ils_avg_salary_1y",
        ),
        ("fe_bki_limit_to_balance", "hdb_bki_total_max_limit", "total_rur_amt_cm_avg"),
        ("fe_debt_to_bki_limit", "hdb_outstand_sum", "hdb_bki_total_max_limit"),
        ("fe_cc_limit_share", "hdb_bki_total_cc_max_limit", "hdb_bki_total_max_limit"),
        (
            "fe_pil_limit_share",
            "hdb_bki_total_pil_max_limit",
            "hdb_bki_total_max_limit",
        ),
        ("fe_ip_limit_share", "hdb_bki_total_ip_max_limit", "hdb_bki_total_max_limit"),
        (
            "fe_auto_limit_share",
            "hdb_bki_total_auto_max_limit",
            "hdb_bki_total_max_limit",
        ),
        (
            "fe_active_products_share",
            "hdb_bki_total_active_products",
            "hdb_bki_total_products",
        ),
        (
            "fe_active_cc_limit_share",
            "hdb_bki_active_cc_max_limit",
            "hdb_bki_total_cc_max_limit",
        ),
        (
            "fe_active_pil_limit_share",
            "hdb_bki_active_pil_max_limit",
            "hdb_bki_total_pil_max_limit",
        ),
        ("fe_active_pil_cnt_share", "hdb_bki_active_pil_cnt", "hdb_bki_total_pil_cnt"),
        ("fe_other_credits_share", "other_credits_count", "bki_total_products"),
        # 6) Просрочки: качество долговой истории относительно долга, лимитов и денежных потоков.
        ("fe_overdue_to_debt", "hdb_ovrd_sum", "hdb_outstand_sum"),
        (
            "fe_max_overdue_to_limit",
            "hdb_bki_total_max_overdue_sum",
            "hdb_bki_total_max_limit",
        ),
        ("fe_overdue_to_cr_turn", "hdb_ovrd_sum", "turn_cur_cr_avg_v2"),
        (
            "fe_pil_overdue_to_pil_limit",
            "hdb_bki_total_pil_max_overdue",
            "hdb_bki_total_pil_max_limit",
        ),
        (
            "fe_cc_overdue_to_cc_limit",
            "hdb_bki_total_cc_max_overdue",
            "hdb_bki_total_cc_max_limit",
        ),
        ("fe_total_overdue_to_total_debt", "total_sum", "hdb_outstand_sum"),
        ("fe_ovrd_sum_to_total_sum", "ovrd_sum", "total_sum"),
        # 7) Расходы: траты относительно доходных потоков и ускорение/замедление трат.
        ("fe_spend_3m_to_cr_turn", "avg_3m_all", "avg_credit_turn_rur"),
        ("fe_spend_6m_to_cr_turn", "avg_6m_all", "turn_cur_cr_avg_v2"),
        ("fe_spend_3m_to_6m", "avg_3m_all", "avg_6m_all"),
        ("fe_purchase_1m_to_spend_3m", "summarur_1m_purch", "avg_3m_all"),
        ("fe_purchase_1m_to_cr_turn", "summarur_1m_purch", "avg_credit_turn_rur"),
        (
            "fe_cash_90d_to_cr_turn",
            "amount_by_category_90d__summarur_amt__sum__cashflowcategory_name__vydacha_nalichnyh_v_bankomate",
            "turn_cur_cr_avg_v2",
        ),
        (
            "fe_money_txn_3m_to_6m",
            "avg_3m_money_transactions",
            "avg_6m_money_transactions",
        ),
        # 9) P2P/СБП/переводы.
        (
            "fe_sbp_in_out_ratio",
            "by_category__amount__sum__eoperation_type_name__vhodjaschij_bystryj_platezh_sbp",
            "by_category__amount__sum__eoperation_type_name__ishodjaschij_bystryj_platezh_sbp",
        ),
        (
            "fe_incoming_sbp_to_cr_turn",
            "by_category__amount__sum__eoperation_type_name__vhodjaschij_bystryj_platezh_sbp",
            "turn_cur_cr_avg_v2",
        ),
        (
            "fe_own_transfer_share",
            "by_category__amount__sum__eoperation_type_name__perevod_mezhdu_svoimi_schetami",
            "turn_cur_db_avg_v2",
        ),
        # 10) Работа/занятость.
        (
            "fe_salary_per_total_seniority",
            "dp_ils_avg_salary_1y",
            "dp_ils_total_seniority",
        ),
        ("fe_salary_per_max_seniority", "dp_ils_avg_salary_1y", "dp_ils_max_seniority"),
        (
            "fe_job_changes_to_seniority",
            "dp_ils_cnt_changes_1y",
            "dp_ils_total_seniority",
        ),
        (
            "fe_companies_to_seniority",
            "dp_ils_uniq_companies_1y",
            "dp_ils_total_seniority",
        ),
        (
            "fe_multi_job_days_to_seniority",
            "dp_ils_days_multiple_job_cnt_5y",
            "dp_ils_total_seniority",
        ),
        (
            "fe_simultaneous_jobs_to_companies",
            "dp_ils_avg_simultanious_jobs_5y",
            "dp_ils_uniq_companies_1y",
        ),
        (
            "fe_ip_days_share_to_seniority",
            "dp_ils_days_ip_share_5y",
            "dp_ils_total_seniority",
        ),
        (
            "fe_dismissal_to_companies",
            "dp_ewb_dismissal_due_contract_violation_by_lb_cnt",
            "dp_ils_uniq_companies_1y",
        ),
        # 11) Мобильная/телеком активность.
        ("fe_mobile_sessions_per_active_day", "mob_total_sessions", "mob_cnt_days"),
        (
            "fe_mobile_active_to_last_txn_days",
            "mob_cnt_days",
            "days_to_last_transaction",
        ),
        ("fe_sms_to_voice_ratio", "smsInWavg6m", "cntVoiceOutMob6m"),
        ("fe_voice_to_group_size", "cntVoiceOutMob6m", "calledCtnOutGroup"),
        ("fe_business_subs_to_group", "businessTelSubs", "calledCtnOutGroup"),
        ("fe_region_trips_to_voice", "cntRegionTripsWavg1m", "cntVoiceOutMob6m"),
        ("fe_blocks_to_voice", "cntBlockWavg6m", "cntVoiceOutMob6m"),
        ("fe_winback_to_lifetime", "winback_cnt", "lifetimeComp"),
        # 12) Заявка на кредит.
        ("fe_loan_to_cr_turn", "loan_cur_amt", "turn_cur_cr_avg_v2"),
        ("fe_loan_to_salary_1y", "loan_cur_amt", "dp_ils_avg_salary_1y"),
        ("fe_loan_to_bki_limit", "loan_cur_amt", "hdb_bki_total_max_limit"),
        ("fe_loan_to_balance", "loan_cur_amt", "total_rur_amt_cm_avg"),
        ("fe_loan_to_debt", "loan_cur_amt", "hdb_outstand_sum"),
        # 13) Возрастные отношения.
        ("fe_cr_turn_per_age", "turn_cur_cr_avg_v2", "age"),
        ("fe_balance_per_age", "total_rur_amt_cm_avg", "age"),
        ("fe_bki_limit_per_age", "hdb_bki_total_max_limit", "age"),
        ("fe_debt_per_age", "hdb_outstand_sum", "age"),
        ("fe_products_per_age", "hdb_bki_total_products", "age"),
        ("fe_cards_per_age", "acard", "age"),
    ]

    exprs = [
        div(pl.col(num), pl.col(den)).alias(name) for name, num, den in ratio_specs
    ]

    # 1) Денежные потоки: относительный разрыв кредитовых и дебетовых оборотов.
    exprs += [
        div(
            pl.col("avg_cur_cr_turn") - pl.col("avg_cur_db_turn"),
            pl.col("avg_cur_db_turn"),
        ).alias("fe_cr_minus_db_rel_3m"),
        div(
            pl.col("turn_cur_cr_sum_v2"),
            pl.col("turn_cur_cr_sum_v2") + pl.col("turn_cur_db_sum_v2"),
        ).alias("fe_cr_share_in_turnover_12m"),
    ]

    # 3) Стабильность оборотов: размах относительно среднего.
    exprs += [
        div(
            pl.col("turn_cur_cr_max_v2") - pl.col("turn_cur_cr_min_v2"),
            pl.col("turn_cur_cr_avg_v2"),
        ).alias("fe_cr_range_to_avg"),
        div(
            pl.col("turn_cur_db_max_v2") - pl.col("turn_cur_db_min_v2"),
            pl.col("turn_cur_db_avg_v2"),
        ).alias("fe_db_range_to_avg"),
    ]

    # 4) Балансы/накопления: размах баланса за месяц.
    exprs += [
        div(
            pl.col("max_balance_rur_amt_1m_af") - pl.col("min_balance_rur_amt_1m_af"),
            pl.col("avg_balance_rur_amt_1m_af"),
        ).alias("fe_balance_range_to_avg_1m"),
    ]

    # 7) Расходы: приведение разных окон к месячной базе.
    exprs += [
        div(
            pl.col("avg_amount_daily_transactions_90d") * 30.0,
            pl.col("turn_cur_cr_avg_v2"),
        ).alias("fe_daily_txn_90d_month_to_cr_turn"),
        div(
            pl.col("transaction_category_supermarket_sum_cnt_d15") * 4.0,
            pl.col("transaction_category_supermarket_sum_cnt_m2"),
        ).alias("fe_supermarket_cnt_d15_to_2m"),
        div(
            pl.col("transaction_category_supermarket_sum_amt_d15") * 4.0,
            pl.col("avg_by_category__amount__sum__cashflowcategory_name__supermarkety"),
        ).alias("fe_supermarket_amt_d15_to_2m"),
        div(
            pl.col("transaction_category_restaurants_sum_amt_m2") / 2.0,
            pl.col("avg_6m_restaurants"),
        ).alias("fe_restaurants_2m_to_6m"),
    ]

    # 8) Структура потребления: доли категорий в общих расходах.
    food_cols = [
        "avg_by_category__amount__sum__cashflowcategory_name__supermarkety",
        "avg_by_category__amount__sum__cashflowcategory_name__gipermarkety",
        "avg_by_category__amount__sum__cashflowcategory_name__produkty",
        "avg_by_category__amount__sum__cashflowcategory_name__set_supermarketov",
    ]
    rest_cols = [
        "avg_by_category__amount__sum__cashflowcategory_name__kafe",
        "avg_6m_restaurants",
        "transaction_category_restaurants_sum_amt_m2",
    ]
    luxury_cols = [
        "avg_6m_hotels",
        "avg_6m_travel",
        "avg_by_category__amount__sum__cashflowcategory_name__puteshestvija",
        "avg_by_category__amount__sum__cashflowcategory_name__oteli",
    ]
    clothing_cols = [
        "avg_6m_clothing",
        "avg_by_category__amount__sum__cashflowcategory_name__odezhda",
        "avg_by_category__amount__sum__cashflowcategory_name__kosmetika",
    ]
    basic_cols = food_cols + [
        "avg_3m_healthcare_services",
        "avg_6m_government_services",
    ]
    discretionary_cols = (
        luxury_cols
        + clothing_cols
        + [
            "avg_by_category__amount__sum__cashflowcategory_name__kafe",
            "avg_6m_restaurants",
        ]
    )

    exprs += [
        div(hsum(food_cols), pl.col("avg_6m_all")).alias("fe_food_share"),
        div(hsum(rest_cols), pl.col("avg_6m_all")).alias("fe_restaurants_share"),
        div(hsum(luxury_cols), pl.col("avg_6m_all")).alias("fe_luxury_travel_share"),
        div(hsum(clothing_cols), pl.col("avg_6m_all")).alias(
            "fe_clothing_cosmetics_share"
        ),
        div(hsum(basic_cols), pl.col("avg_6m_all")).alias("fe_basic_needs_share"),
        div(hsum(discretionary_cols), pl.col("avg_6m_all")).alias(
            "fe_discretionary_share"
        ),
        div(pl.col("avg_6m_money_transactions"), pl.col("avg_6m_all")).alias(
            "fe_finance_services_share"
        ),
        div(hsum(discretionary_cols), hsum(basic_cols)).alias(
            "fe_discretionary_to_basic"
        ),
    ]

    # 9) P2P/СБП/переводы: общий объем исходящих переводов относительно оборотов.
    p2p_out_cols = [
        "by_category__amount__sum__eoperation_type_name__perevod_po_nomeru_telefona",
        "by_category__amount__sum__eoperation_type_name__perevod_s_karty_na_kartu",
        "by_category__amount__sum__eoperation_type_name__perevod_mezhdu_svoimi_schetami",
    ]

    exprs += [
        div(hsum(p2p_out_cols), pl.col("turn_cur_cr_avg_v2")).alias(
            "fe_p2p_out_to_cr_turn"
        ),
        div(hsum(p2p_out_cols), pl.col("turn_cur_db_avg_v2")).alias(
            "fe_p2p_out_to_db_turn"
        ),
    ]

    # 14) Общие прокси: агрегаты дохода, расходов, богатства, кредитной емкости и долговой нагрузки.
    exprs += [
        hsum(
            [
                "turn_cur_cr_avg_v2",
                "avg_credit_turn_rur",
                "dp_payoutincomedata_payout_avg_3_month",
                "dp_ils_paymentssum_avg_12m",
            ]
        ).alias("fe_income_flow_proxy"),
        hsum(
            [
                "avg_3m_all",
                "avg_6m_all",
                "summarur_1m_purch",
            ]
        ).alias("fe_spending_proxy"),
        hsum(
            [
                "total_rur_amt_cm_avg",
                "curr_rur_amt_cm_avg",
                "dda_rur_amt_curr_v2",
                "avg_balance_rur_amt_1m_af",
            ]
        ).alias("fe_wealth_proxy"),
        hsum(
            [
                "hdb_bki_total_max_limit",
                "hdb_bki_total_cc_max_limit",
                "hdb_bki_total_pil_max_limit",
                "hdb_bki_total_ip_max_limit",
            ]
        ).alias("fe_credit_capacity_proxy"),
        hsum(
            [
                "hdb_outstand_sum",
                "hdb_relend_outstand_sum",
                "hdb_other_outstand_sum",
            ]
        ).alias("fe_debt_burden_proxy"),
    ]

    df = df.with_columns(exprs)

    # 15) Отношения прокси: общие нелинейные финансовые связи для бустинга.
    return df.with_columns(
        [
            (pl.col("fe_income_flow_proxy") - pl.col("fe_spending_proxy")).alias(
                "fe_income_minus_spending_proxy"
            ),
            div(pl.col("fe_wealth_proxy"), pl.col("fe_spending_proxy")).alias(
                "fe_wealth_to_spending"
            ),
            div(
                pl.col("fe_credit_capacity_proxy"), pl.col("fe_income_flow_proxy")
            ).alias("fe_credit_capacity_to_income_flow"),
            div(pl.col("fe_debt_burden_proxy"), pl.col("fe_income_flow_proxy")).alias(
                "fe_debt_to_income_flow"
            ),
            div(pl.col("fe_spending_proxy"), pl.col("fe_income_flow_proxy")).alias(
                "fe_spending_to_income_flow"
            ),
            div(pl.col("fe_wealth_proxy"), pl.col("fe_income_flow_proxy")).alias(
                "fe_wealth_to_income_flow"
            ),
            div(pl.col("fe_debt_burden_proxy"), pl.col("fe_wealth_proxy")).alias(
                "fe_debt_to_wealth"
            ),
            div(
                pl.col("fe_credit_capacity_proxy"), pl.col("fe_debt_burden_proxy")
            ).alias("fe_credit_capacity_to_debt"),
        ]
    )
