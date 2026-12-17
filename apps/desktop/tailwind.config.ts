import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "var(--color-bg)",
        surface: {
          DEFAULT: "var(--color-surface)",
          elevated: "var(--color-surface-elevated)",
          inset: "var(--color-surface-inset)",
        },
        border: {
          DEFAULT: "var(--color-border)",
          input: "var(--color-border-input)",
        },
        text: {
          DEFAULT: "var(--color-text)",
          muted: "var(--color-text-muted)",
          disabled: "var(--color-text-disabled)",
        },
        accent: {
          DEFAULT: "var(--color-accent)",
          hover: "var(--color-accent-hover)",
        },
        "on-accent": "var(--color-on-accent)",
        link: "var(--color-link)",
        info: {
          DEFAULT: "var(--color-info)",
          surface: "var(--color-info-surface)",
        },
        success: {
          DEFAULT: "var(--color-success)",
          surface: "var(--color-success-surface)",
        },
        "on-success": "var(--color-on-success)",
        warning: {
          DEFAULT: "var(--color-warning)",
          surface: "var(--color-warning-surface)",
        },
        "on-warning": "var(--color-on-warning)",
        danger: {
          DEFAULT: "var(--color-danger)",
          surface: "var(--color-danger-surface)",
        },
        "on-danger": "var(--color-on-danger)",
        crop: {
          1: "var(--color-crop-1)",
          2: "var(--color-crop-2)",
          3: "var(--color-crop-3)",
          4: "var(--color-crop-4)",
          5: "var(--color-crop-5)",
          6: "var(--color-crop-6)",
        },
      },
      fontFamily: {
        sans: ["var(--font-sans)"],
        mono: ["var(--font-mono)"],
      },
      fontSize: {
        "2xs": ["var(--text-2xs)", { lineHeight: "var(--leading-2xs)", fontWeight: "500" }],
        xs: ["var(--text-xs)", { lineHeight: "var(--leading-xs)", fontWeight: "500" }],
        sm: ["var(--text-sm)", { lineHeight: "var(--leading-sm)", fontWeight: "400" }],
        base: ["var(--text-base)", { lineHeight: "var(--leading-base)", fontWeight: "400" }],
        lg: ["var(--text-lg)", { lineHeight: "var(--leading-lg)", fontWeight: "600" }],
        xl: ["var(--text-xl)", { lineHeight: "var(--leading-xl)", fontWeight: "700" }],
        display: ["var(--text-display)", { lineHeight: "var(--leading-display)", fontWeight: "700" }],
      },
      borderRadius: {
        sm: "var(--radius-sm)",
        md: "var(--radius-md)",
        lg: "var(--radius-lg)",
        pill: "var(--radius-pill)",
      },
      boxShadow: {
        card: "var(--shadow-card)",
        pop: "var(--shadow-pop)",
      },
      transitionDuration: {
        fast: "var(--motion-fast)",
        base: "var(--motion-base)",
      },
      transitionTimingFunction: {
        studio: "var(--motion-ease)",
      },
    },
  },
  plugins: [],
};

export default config;
