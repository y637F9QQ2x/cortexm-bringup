/*
 * Small Cortex-M firmware images for the golden tests of this plugin (MIT, see LICENSE).
 *
 * One source, several variants selected with -D (see tools/make_golden_images.py):
 *   VARIANT_M4      ARMv7-M, CMSIS-style vector table with 82 interrupts (STM32F4-like layout)
 *   VARIANT_GECKO   VARIANT_M4 with an application properties pointer in vector slot 13
 *   VARIANT_M0      ARMv6-M (Cortex-M0+), 32 interrupts, reserved mainline slots
 *   VARIANT_BOOT    a bootloader that points VTOR at an application and jumps to it
 *   VARIANT_SECURE  ARMv8-M Mainline secure image with non-secure callable entry functions
 *
 * The vector table, the reset handler and the weak default handlers follow the CMSIS
 * startup conventions (Reset_Handler, Default_Handler, <NAME>_IRQHandler), written in C.
 */
#include <stdint.h>

#define REG(address) (*(volatile uint32_t *)(address))
#define WEAK_DEFAULT __attribute__((weak, alias("Default_Handler")))

typedef void (*vector_t)(void);

extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;

int main(void);
void Reset_Handler(void);
void Default_Handler(void);

void NMI_Handler(void) WEAK_DEFAULT;
void MemManage_Handler(void) WEAK_DEFAULT;
void BusFault_Handler(void) WEAK_DEFAULT;
void UsageFault_Handler(void) WEAK_DEFAULT;
void SecureFault_Handler(void) WEAK_DEFAULT;
void SVC_Handler(void) WEAK_DEFAULT;
void DebugMon_Handler(void) WEAK_DEFAULT;
void PendSV_Handler(void) WEAK_DEFAULT;

volatile uint32_t g_ticks;
volatile uint32_t g_faults;
uint32_t g_data_word = 0x12345678u;

void Default_Handler(void)
{
    for (;;) {
    }
}

void HardFault_Handler(void)
{
    g_faults++;
    for (;;) {
    }
}

void SysTick_Handler(void)
{
    g_ticks++;
}

void USART1_IRQHandler(void)
{
    g_ticks += 0x100u;
}

void TIM2_IRQHandler(void)
{
    g_ticks += 0x10000u;
}

#if defined(VARIANT_M4) || defined(VARIANT_GECKO)
#define IRQS 82
#elif defined(VARIANT_M0)
#define IRQS 32
#elif defined(VARIANT_BOOT)
#define IRQS 16
#elif defined(VARIANT_SECURE)
#define IRQS 48
#else
#error "choose a variant"
#endif

#if defined(VARIANT_GECKO)
struct app_properties {
    uint32_t magic[4];
    uint32_t struct_version;
    uint32_t signature_type;
    uint32_t signature_location;
};

__attribute__((used)) const struct app_properties g_app_properties = {
    {0x13b55a7du, 0x9c7f4b4du, 0x4b8a1c6bu, 0x6a5e74b3u}, 0x00000101u, 0u, 0u};
#define SLOT13 ((vector_t)(uintptr_t)&g_app_properties)
#else
#define SLOT13 0
#endif

#if defined(VARIANT_SECURE)
#define SLOT7 SecureFault_Handler
#else
#define SLOT7 0
#endif

#if defined(VARIANT_M0)
#define MAINLINE(handler) 0
#else
#define MAINLINE(handler) handler
#endif

__attribute__((section(".isr_vector"), used)) const vector_t g_vectors[16 + IRQS] = {
    (vector_t)(uintptr_t)&_estack,
    Reset_Handler,
    NMI_Handler,
    HardFault_Handler,
    MAINLINE(MemManage_Handler),
    MAINLINE(BusFault_Handler),
    MAINLINE(UsageFault_Handler),
    SLOT7,
    0,
    0,
    0,
    SVC_Handler,
    MAINLINE(DebugMon_Handler),
    SLOT13,
    PendSV_Handler,
    SysTick_Handler,
    [16 ... 16 + IRQS - 1] = Default_Handler,
#if IRQS > 37
    [16 + 28] = TIM2_IRQHandler,
    [16 + 37] = USART1_IRQHandler,
#else
    [16 + 9] = TIM2_IRQHandler,
    [16 + 12] = USART1_IRQHandler,
#endif
};

void SystemInit(void)
{
#if !defined(VARIANT_M0)
    REG(0xE000ED88) |= 0xF00000u; /* CPACR: enable the FPU */
#endif
}

void Reset_Handler(void)
{
    uint32_t *source = &_sidata;
    for (uint32_t *word = &_sdata; word < &_edata;) {
        *word++ = *source++;
    }
    for (uint32_t *word = &_sbss; word < &_ebss;) {
        *word++ = 0;
    }
    SystemInit();
    main();
    for (;;) {
    }
}

#if defined(VARIANT_M4) || defined(VARIANT_GECKO)
static void mpu_setup(void)
{
    REG(0xE000ED98) = 0;          /* MPU_RNR: region 0 */
    REG(0xE000ED9C) = 0x08000000; /* MPU_RBAR */
    REG(0xE000EDA0) = 0x0302002F; /* MPU_RASR: 16 MiB, read-only, enabled */
    REG(0xE000ED98) = 1;
    REG(0xE000ED9C) = 0x20000000;
    REG(0xE000EDA0) = 0x13000021; /* 128 KiB, full access, XN */
    REG(0xE000ED94) = 5;          /* MPU_CTRL: ENABLE, PRIVDEFENA */
}

int main(void)
{
    REG(0xE000ED08) = (uint32_t)(uintptr_t)g_vectors; /* VTOR */
    mpu_setup();
    REG(0x42470000) = 1; /* bit-band alias of RCC bit */
    REG(0xE000E010) = 7; /* SysTick CTRL */
    for (;;) {
        g_data_word++;
    }
}
#elif defined(VARIANT_M0)
int main(void)
{
    REG(0xE000E100) = 1u << 9; /* NVIC_ISER: TIM2 */
    REG(0xE000E010) = 7;
    for (;;) {
        g_data_word++;
    }
}
#elif defined(VARIANT_BOOT)
#define APP_BASE 0x08004000u

int main(void)
{
    const uint32_t *app = (const uint32_t *)APP_BASE;
    if ((app[0] & 0x2FFE0000u) == 0x20000000u) {
        REG(0xE000ED08) = APP_BASE; /* VTOR: the application's table */
        __asm__ volatile("msr msp, %0" : : "r"(app[0]));
        ((vector_t)(uintptr_t)app[1])();
    }
    for (;;) {
        g_data_word++;
    }
}
#elif defined(VARIANT_SECURE)
int __attribute__((cmse_nonsecure_entry)) secure_add(int left, int right)
{
    return left + right + (int)g_data_word;
}

int __attribute__((cmse_nonsecure_entry)) secure_ticks(void)
{
    return (int)g_ticks;
}

/* The secure gateway veneers a CMSE-aware linker places in the Non-secure Callable region:
   SG (0xE97F 0xE97F), then B.W to the entry function. */
__asm__(".section .gnu.sgstubs,\"ax\",%progbits\n"
        ".balign 32\n"
        ".global secure_add_veneer\n"
        ".type secure_add_veneer, %function\n"
        ".thumb_func\n"
        "secure_add_veneer:\n"
        ".inst.w 0xe97fe97f\n"
        "b.w __acle_se_secure_add\n"
        ".global secure_ticks_veneer\n"
        ".type secure_ticks_veneer, %function\n"
        ".thumb_func\n"
        "secure_ticks_veneer:\n"
        ".inst.w 0xe97fe97f\n"
        "b.w __acle_se_secure_ticks\n"
        ".text\n");

int main(void)
{
    REG(0xE000EDD8) = 0;          /* SAU_RNR */
    REG(0xE000EDDC) = 0x10007E00; /* SAU_RBAR */
    REG(0xE000EDE0) = 0x10007FE3; /* SAU_RLAR: NSC, enabled */
    REG(0xE000EDD0) = 1;          /* SAU_CTRL: ENABLE */
    for (;;) {
        g_data_word++;
    }
}
#endif
