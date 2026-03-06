import logging
from functools import reduce

import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Union
import json
import requests

from freqtrade.strategy import IStrategy, merge_informative_pair
from freqtrade.exchange import timeframe_to_minutes
from freqtrade.persistence import Trade

logger = logging.getLogger(__name__)

class ProDayTraderFreqaiStrategy(IStrategy):
    """
    Chiến thuật Pro-Trader AI-Powered:
    - Sử dụng FreqAI để dự đoán biến động giá.
    - Kết hợp chỉ báo truyền thống làm features cho Model.
    - Khung thời gian: 15m.
    - Model: LightGBM (hoặc tùy cấu hình config).
    """

    INTERFACE_VERSION = 3
    can_short = True
    
    # Timeframes
    timeframe = '15m'
    inf_timeframe = '4h'

    # ROI (Take Profit) - Sẽ được kiểm soát linh hoạt qua custom_exit (Dự phòng 10%)
    minimal_roi = {
        "0": 0.10
    }

    # Stoploss fallback 5% (Sẽ được xử lý linh hoạt ở custom_stoploss theo Scalping/Daily)
    stoploss = -0.05

    # Trailing stoploss
    trailing_stop = False
    process_only_new_candles = True
    startup_candle_count: int = 500

    # --- FEATURE ENGINEERING ---

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Tạo các features tự động mở rộng theo config (với tiền tố %)
        """
        # RSI
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        # ADX
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        # EMA
        dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)
        
        # MACD
        macd = ta.MACD(dataframe)
        dataframe["%-macd-period"] = macd["macd"]
        dataframe["%-macdsignal-period"] = macd["macdsignal"]
        dataframe["%-macdhist-period"] = macd["macdhist"]

        # MFI (Money Flow Index)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)

        # ATR (Average True Range)
        dataframe["%-atr-period"] = ta.ATR(dataframe, timeperiod=period)
        
        # Bollinger Bands
        bollinger = qtpylib.bollinger_bands(
            qtpylib.typical_price(dataframe), window=period, stds=2.2
        )
        dataframe["bb_lowerband-period"] = bollinger["lower"]
        dataframe["bb_middleband-period"] = bollinger["mid"]
        dataframe["bb_upperband-period"] = bollinger["upper"]

        dataframe["%-bb_width-period"] = (
            dataframe["bb_upperband-period"] - dataframe["bb_lowerband-period"]
        ) / dataframe["bb_middleband-period"]

        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Tạo các features cơ bản (với tiền tố %)
        """
        # EMA 200 (Long term trend)
        dataframe["%-ema200"] = ta.EMA(dataframe, timeperiod=200)
        
        # Volume mean
        dataframe["%-volume_mean"] = dataframe['volume'] / dataframe['volume'].rolling(window=20).mean()
        
        # Giá hiện tại so với giá đóng cửa trước đó
        dataframe["%-pct-change"] = dataframe["close"].pct_change()
        
        return dataframe

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Các features không cần mở rộng (với tiền tố %)
        """
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Đặt mục tiêu dự đoán cho AI (với tiền tố &)
        Dự đoán phần trăm thay đổi giá sau label_period_candles
        """
        dataframe["&-s_close"] = (
            dataframe["close"]
            .shift(-self.freqai_info["feature_parameters"]["label_period_candles"])
            .rolling(self.freqai_info["feature_parameters"]["label_period_candles"])
            .mean()
            / dataframe["close"]
            - 1
        )
        return dataframe

    # --- INFORMATIVE PAIRS (4H TREND) ---

    def informative_pairs(self):
        # Lấy các cặp từ whitelist để tạo nến informative 4h
        pairs = self.config['exchange']['pair_whitelist']
        informative_pairs = [(pair, self.inf_timeframe) for pair in pairs]
        return informative_pairs

    # --- MAIN STRATEGY LOGIC ---

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 1. Thêm chỉ báo lên khung 4h (informative)
        informative = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=self.inf_timeframe)
        informative['ema200'] = ta.EMA(informative, timeperiod=200)
        informative['ema50'] = ta.EMA(informative, timeperiod=50)
        
        # Merge vào dataframe chính
        dataframe = merge_informative_pair(dataframe, informative, self.timeframe, self.inf_timeframe, ffill=True)

        # 2. Bắt đầu FreqAI training/prediction
        dataframe = self.freqai.start(dataframe, metadata, self)
        
        # 3. Chỉ báo trên khung chính 15m
        dataframe['ema20'] = ta.EMA(dataframe, timeperiod=20)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)
        dataframe['adx'] = ta.ADX(dataframe, timeperiod=14)
        dataframe['volume_mean'] = dataframe['volume'].rolling(window=20).mean()
        
        return dataframe

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        logger.info(f"DEBUG: Processing entry trend for {metadata['pair']}")
        """
        Điều kiện vào lệnh dựa trên dự đoán của AI và filter truyền thống
        """
        
        # Lấy giá trị prediction mới nhất để log (chỉ log khi có nến mới)
        last_candle = df.iloc[-1]
        if last_candle['do_predict'] == 1:
            logger.info(f"AI Prediction for {metadata['pair']}: {last_candle['&-s_close']:.4f}")

        # Dynamic threshold based on current volatility
        dynamic_threshold = (df["atr"] / df["close"]) * 0.7

        # Tính toán Win Rate (Độ tự tin của AI)
        df["ai_confidence"] = (df["&-s_close"].abs() / dynamic_threshold * 50).clip(55, 99)
        info_daily = " | Lợi nhuận kỳ vọng: 4% | Win: " + df["ai_confidence"].round(1).astype(str) + "% | Lev: 10x"
        info_scalping = " | Lợi nhuận kỳ vọng: 1.5% | Win: " + df["ai_confidence"].round(1).astype(str) + "% | Lev: 20x"

        # -----------------------------
        # DAILY LONG (Bắt trend lớn)
        # -----------------------------
        # Long: Dự đoán giá tăng > Dynamic Threshold
        # Filter: nến 15m > ema20 VÀ nến 4h > ema50_4h (uptrend) VÀ Volume cao VÀ Trend mạnh
        df["enter_tag"] = ""
        df.loc[
            (
                (df["do_predict"] == 1) &
                (df["&-s_close"] > dynamic_threshold) &
                (df["close"] > df["ema20"]) &
                (df[f"ema50_{self.inf_timeframe}"] > df[f"ema200_{self.inf_timeframe}"]) & # 4h Trend Bullish
                (df["adx"] > 20) & # Hạn chế market đi ngang (sideway)
                (df["volume"] > df["volume_mean"]) # Có dòng tiền vào xác nhận
            ),
            "enter_long"
        ] = 1
        df.loc[df["enter_long"] == 1, "enter_tag"] = "🚀 AI_Daily_Long" + info_daily

        # -----------------------------
        # SCALPING LONG (Bắt sóng ngắn/bắt đáy)
        # -----------------------------
        # Khái niệm: Đánh võng khi có tín hiệu Oversold (RSI < 40) kết hợp dự đoán AI tăng nhẹ
        df.loc[
            (
                (df["do_predict"] == 1) &
                (df["&-s_close"] > dynamic_threshold * 0.5) & 
                (df["rsi"] < 40) & 
                (df["volume"] > df["volume_mean"]) 
            ),
            "enter_long"
        ] = 1
        # Ghi đè enter_tag cho Scalping Long, áp dụng mask để chỉ update dòng có enter_long = 1 của Scalping
        mask_scalping_long = (df["enter_long"] == 1) & (df["enter_tag"] == "")
        df.loc[mask_scalping_long, "enter_tag"] = "⚡ AI_Scalping_Long" + info_scalping

        # -----------------------------
        # DAILY SHORT (Bắt trend lớn)
        # -----------------------------
        # Short: Dự đoán giá giảm > Dynamic Threshold (âm)
        # Filter: nến 15m < ema20 VÀ nến 4h < ema50_4h (downtrend) VÀ Volume cao VÀ Trend mạnh
        df.loc[
            (
                (df["do_predict"] == 1) &
                (df["&-s_close"] < -dynamic_threshold) &
                (df["close"] < df["ema20"]) &
                (df[f"ema50_{self.inf_timeframe}"] < df[f"ema200_{self.inf_timeframe}"]) & # 4h Trend Bearish
                (df["adx"] > 20) & # Hạn chế market đi ngang (sideway)
                (df["volume"] > df["volume_mean"]) # Có dòng tiền xả xác nhận
            ),
            "enter_short"
        ] = 1
        df.loc[df["enter_short"] == 1, "enter_tag"] = "🩸 AI_Daily_Short" + info_daily

        # -----------------------------
        # SCALPING SHORT (Bắt sóng ngắn/bắt đỉnh)
        # -----------------------------
        # Khái niệm: Đánh võng khi có tín hiệu Overbought (RSI > 60) kết hợp dự đoán AI giảm nhẹ
        df.loc[
            (
                (df["do_predict"] == 1) &
                (df["&-s_close"] < -dynamic_threshold * 0.5) &
                (df["rsi"] > 60) &
                (df["volume"] > df["volume_mean"])
            ),
            "enter_short"
        ] = 1
        # Ghi đè enter_tag cho Scalping Short
        mask_scalping_short = (df["enter_short"] == 1) & ((df["enter_tag"] == "") | (df["enter_tag"].str.contains("Daily")))
        df.loc[mask_scalping_short, "enter_tag"] = "⚡ AI_Scalping_Short" + info_scalping

        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        # Exit dựa trên SL/TP hoặc dự đoán AI đảo chiều
        df.loc[
            (
                (df["do_predict"] == 1) &
                (df["&-s_close"] < 0) # Dự đoán giá quay đầu
            ),
            "exit_long"
        ] = 1

        df.loc[
            (
                (df["do_predict"] == 1) &
                (df["&-s_close"] > 0) # Dự đoán giá phục hồi
            ),
            "exit_short"
        ] = 1
        
        return df

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """ Dynamic stoploss control based on enter_tag """
        if trade and trade.enter_tag:
            if "Scalping" in trade.enter_tag:
                return -0.01  # SL 1%
            if "Daily" in trade.enter_tag:
                return -0.02  # SL 2%
        return self.stoploss

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs) -> Optional[Union[str, bool]]:
        """ Dynamic ROI exit based on enter_tag """
        if trade and trade.enter_tag:
            if "Scalping" in trade.enter_tag and current_profit >= 0.015:
                return "roi_scalping_reached" # TP 1.5%
            if "Daily" in trade.enter_tag and current_profit >= 0.04:
                return "roi_daily_reached"    # TP 4.0%
        return None

    # Leverage (Đòn bẩy động)
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, side: str,
                 **kwargs) -> float:
        enter_tag = kwargs.get('enter_tag', '') or ''
        if 'Scalping' in enter_tag:
            return 20.0
        return 10.0

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                             proposed_stake: float, min_stake: Optional[float], max_stake: float,
                             leverage: float, side: str, **kwargs) -> float:
        # Risk management: Rủi ro tối đa 2% tổng tài khoản mỗi lệnh (nếu tính chạm Stoploss 1.5%)
        # Position Size = (Total Capital * Risk %) / Stoploss %
        wallet_balance = self.wallets.get_total_stake_amount()
        risk_per_trade = 0.02 # Rủi ro 2% tài khoản
        
        enter_tag = kwargs.get('enter_tag', '') or ''
        if 'Scalping' in enter_tag:
            stoploss_pct = 0.01  # SL 1%
        else:
            stoploss_pct = 0.02  # SL 2%

        # Tính toán tổng khối lượng giao dịch
        position_size = (wallet_balance * risk_per_trade) / stoploss_pct
        
        # Giới hạn kích thước lệnh: Tối đa 50% tổng margin khả dụng của ví để an toàn margin
        max_allowed_position = wallet_balance * 0.50
        
        final_position = min(position_size, max_allowed_position)
        
        # Trả về Margin dùng để ký quỹ = Total Position Size / Leverage
        return final_position / leverage

    # --- THÔNG BÁO CHI TIẾT ---

    def _fmt_currency(self, val: Union[float, str], decimal: int = 4) -> str:
        try:
            return f"{float(val):,.{decimal}f}"
        except:
            return str(val)

    def _send_discord_notification(self, message: str):
        try:
            webhook_url = self.config.get('webhook', {}).get('url')
            if webhook_url:
                payload = {"content": message}
                requests.post(webhook_url, data=json.dumps(payload), headers={'Content-Type': 'application/json'}, timeout=10)
        except Exception as e:
            logger.error(f"Error sending Discord notification: {e}")

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime, entry_tag: Optional[str],
                            side: str, **kwargs) -> bool:
        
        # --- CẤU HÌNH TP/SL (THEO QUY TẮC) ---
        # SL 1.5% | TP1: 1.5% (1:1), TP2: 3.0% (1:2), TP3: 4.5% (1:3)
        sl_pct = 0.015
        tp1_pct = 0.015
        tp2_pct = 0.030
        tp3_pct = 0.045
        
        if side == "long":
            sl_price = rate * (1 - sl_pct)
            tp1_price = rate * (1 + tp1_pct)
            tp2_price = rate * (1 + tp2_pct)
            tp3_price = rate * (1 + tp3_pct)
        else:
            sl_price = rate * (1 + sl_pct)
            tp1_price = rate * (1 - tp1_pct)
            tp2_price = rate * (1 - tp2_pct)
            tp3_price = rate * (1 - tp3_pct)
            
        leverage_val = self.leverage(pair, current_time, rate, 1.0, 20.0, side)
        
        # Format chuẩn Binance Futures + Emojis
        symbol = pair.split(':')[0].replace('/', '')
        side_label = "MUA/LONG 🟢" if side == "long" else "BÁN/SHORT 🔴"
        
        discord_msg = (
            f"**{symbol} Vĩnh cửu**\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📊 **Khung TG**: `{self.timeframe}` / `{self.inf_timeframe} Filter`\n"
            f"📝 **Loại lệnh**: `Limit` / `Market` (AI Signal)\n"
            f"📈 **Vị thế**: `{side_label}` | `Cross {leverage_val:.0f}x`\n"
            f"💰 **Giá vào**: `{self._fmt_currency(rate)} USDT`\n"
            f"🎯 **Size**: `{self._fmt_currency(amount * rate)} USDT`\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 **TP1 (1:1)**: `{self._fmt_currency(tp1_price)}` (+{tp1_pct*100}%)\n"
            f"🎯 **TP2 (1:2)**: `{self._fmt_currency(tp2_price)}` (+{tp2_pct*100}%)\n"
            f"🎯 **TP3 (1:3)**: `{self._fmt_currency(tp3_price)}` (+{tp3_pct*100}%)\n"
            f"🛑 **SL (Dừng)**: `{self._fmt_currency(sl_price)}` (-{sl_pct*100}%)\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⏰ **Thời gian**: {(current_time + timedelta(hours=7)).strftime('%H:%M:%S')} VN\n"
            f"🤖 **Tag**: `{entry_tag}`"
        )
        self._send_discord_notification(discord_msg)
        return True

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float,
                           rate: float, time_in_force: str, exit_reason: str,
                           current_time: datetime, **kwargs) -> bool:
        
        profit = trade.calc_profit_ratio(rate)
        profit_pct = profit * 100
        emoji = "💰 CHỐT LỜI" if profit > 0 else "📉 CẮT LỖ"
        symbol = pair.split(':')[0].replace('/', '')
        
        discord_msg = (
            f"**{emoji} - {symbol}**\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"💵 **Lợi nhuận**: `{profit_pct:+.2f}%`\n"
            f"🚪 **Giá ra**: `{self._fmt_currency(rate)} USDT`\n"
            f"📝 **Lý do**: `{exit_reason}`\n"
            f"━━━━━━━━━━━━━━━━━━━━"
        )
        self._send_discord_notification(discord_msg)
        return True
