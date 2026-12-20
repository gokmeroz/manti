/* Release X before pressing it on each report page. */
typedef struct { unsigned Buttons; } SceCtrlData;
#define PSP_CTRL_CROSS 1
static int sceCtrlPeekBufferPositive(SceCtrlData *pad, int count)
{
    static unsigned polls;
    pad->Buttons = polls++ % 2;
    return count;
}
