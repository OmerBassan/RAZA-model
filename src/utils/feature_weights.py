import torch
import torch.nn as nn
from typing import List, Optional

class FeatureWeights(nn.Module):
    """
    עוטף משקולות פיצ'רים ב-ParameterDict כדי שיהיו Learnable.
    מאפשר שימוש גם בחישוב Gower וגם במודל (Attention וכו').
    """
    def __init__(self, feature_names, init_val=1.0):
        super().__init__()
        self.weights = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
            for name in feature_names
        })

    def forward(self):
        # מחזיר את המשקולות כ-ParameterDict לשימוש בפונקציות חיצוניות
        return self.weights

    def as_tensor(
        self,
        feature_order: List[str],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        מחזיר טנזור משקולות לפי סדר עמודות ידוע מראש (feature_order),
        כדי להימנע מלולאות פייתון בכל forward ולהאיץ חישוב וקטורי.
        """
        # שליפה לפי סדר נתון מראש
        wlist = [self.weights[name] for name in feature_order]
        w = torch.stack(wlist, dim=0)  # (F,)
        # תאום מכשיר/טיפוס ליעד (ברירת מחדל: כמו הפרמטרים עצמם)
        if device is None:
            device = wlist[0].device
        if dtype is None:
            dtype = wlist[0].dtype
        return w.to(device=device, dtype=dtype)


if __name__ == "__main__":
    print("=== Running FeatureWeights test ===")

    features = ["population", "gdp_per_capita", "inflation"]
    fw = FeatureWeights(features, init_val=1.0)

    # בדיקת יצירה
    print("Weights keys:", list(fw.weights.keys()))

    # בדיקת forward
    wdict = fw()
    print("Forward returns:", {k: float(v.data) for k, v in wdict.items()})

    # בדיקת as_tensor
    order = ["inflation", "population", "gdp_per_capita"]
    wt = fw.as_tensor(order)
    print("as_tensor (ordered):", wt)

    # בדיקת התאמה ל-device
    wt_cpu = fw.as_tensor(order, device="cpu")
    print("Device:", wt_cpu.device, "dtype:", wt_cpu.dtype)

    print("=== End of FeatureWeights test ===")
